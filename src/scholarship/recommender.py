"""
장학금 추천 엔진

1. 자격 필터링  : 학년·전공·대학·학점·소득·거주지역 + (v2) 특수 자격·특정 대학·과정·좁은 지역 조건
2. 유사도 순위화 : 관심 키워드와 장학금 설명의 TF-IDF(글자 n-gram) 코사인 유사도
3. 추천 이유    : 템플릿 문장 (ANTHROPIC_API_KEY가 있으면 LLM 문장 선택 가능)
"""
import os
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 한국장학재단 학자금 지원구간 → 기준 중위소득(%) 근사 대응 (구간 상한)
LEVEL_TO_MEDIAN = {0: 0, 1: 30, 2: 50, 3: 70, 4: 90, 5: 100, 6: 130, 7: 150, 8: 200, 9: 300, 10: 999}
LOW_INCOME_MAX_LEVEL = 4   # '저소득·가정형편' 조건을 충족한다고 보는 소득 구간 상한 (가정)

PROFILE_EXAMPLE = {
    '전공계열': '공학계열', '학년': 2, '대학': '전문대', '학점': 3.8, '소득구간': 4,
    '시도': '경기', '시군구': '성남시', '학교': '', '특수자격': [], '관심': '성적우수 학업 장려',
}


def _split(v):
    return [x for x in str(v).split(',') if x and x != 'nan']


def load_data(path):
    df = pd.read_csv(path, encoding='utf-8-sig', parse_dates=['모집시작일', '모집종료일'])
    for c in ['거주시군구', '요구자격', '우선선발', '제외자격', '특정대학', '자격속지역']:
        if c in df:
            df[c] = df[c].fillna('')
    type_col = df['유형_예측'] if '유형_예측' in df else df['학자금유형구분']
    df['문서'] = (df['상품명'].astype(str) + ' ' + df['학자금유형구분'].astype(str) + ' ' + type_col.astype(str) + ' ' +
                df['지원내역 상세내용'].astype(str) + ' ' + df['특정자격 상세내용'].astype(str) + ' ' +
                df['성적기준 상세내용'].astype(str) + ' ' + df['소득기준 상세내용'].astype(str))
    return df


def required_groups(v):
    """'다문화|장애;대회 입상 경력' → [['다문화','장애'], ['대회 입상 경력']]"""
    return [g.split('|') for g in str(v).split(';') if g and g != 'nan']


def user_status(p):
    """프로필이 충족하는 특수 자격 집합 (소득 구간에서 자동으로 얻는 자격 포함)"""
    s = set(p.get('특수자격') or [])
    if p['소득구간'] == 0:
        s.add('기초·차상위')
    if p['소득구간'] <= LOW_INCOME_MAX_LEVEL or '기초·차상위' in s:
        s.add('저소득·가정형편')
    return s


# ---------------------------------------------------------------- 1. 자격 필터링
def check_eligibility(row, p, version=2):
    """(지원 가능 여부, 메모 리스트). version=1이면 기말 제출판 규칙만 사용"""
    notes = []

    if not row[f'학년_{p["학년"]}']:
        return False, ['학년 조건 불일치']
    if not row[f'전공_{p["전공계열"]}']:
        return False, ['전공 계열 불일치']
    if row['특정학과_확인필요']:
        notes.append('대상 학과 확인 필요')
    if not row['대학_4년제' if p['대학'] == '4년제' else '대학_전문대']:
        return False, ['대학 구분 불일치']
    if row['특정대학_확인필요']:
        notes.append('대상 대학 확인 필요')

    if pd.notna(row['최소학점']):
        if p['학점'] < row['최소학점']:
            return False, [f'학점 기준({row["최소학점"]}) 미달']
    elif row['성적기준_상태'] in ('조건있음', '확인필요'):
        notes.append('성적 기준 확인 필요')

    if pd.notna(row['최대소득구간']):
        if p['소득구간'] > row['최대소득구간']:
            return False, [f'소득 {int(row["최대소득구간"])}구간 이하 대상']
    elif pd.notna(row['최대중위소득']):
        if LEVEL_TO_MEDIAN.get(p['소득구간'], 999) > row['최대중위소득']:
            return False, [f'중위소득 {int(row["최대중위소득"])}% 이하 대상']
    elif row['소득기준_상태'] in ('조건있음', '확인필요'):
        notes.append('소득 구간 확인 필요')

    region, sgg = str(row['거주지역']), row['거주시군구']
    narrow = version >= 2 and bool(row.get('읍면동제한', False))
    if region == '전국':
        pass
    elif region == '시군구':
        if p.get('시군구', '') != sgg:
            return False, [f'{sgg} 거주자 대상']
    elif region == '확인필요':
        if narrow:
            return False, ['읍·면·동 단위 지역 조건']
        notes.append('거주 지역 확인 필요')
    else:
        if p['시도'] not in region.split(','):
            return False, [f'{region} 거주자 대상']
        if sgg and p.get('시군구', '') != sgg:
            return False, [f'{sgg} 거주자 대상']
    if narrow and region != '확인필요':
        if not (sgg and p.get('시군구', '') == sgg):
            return False, ['읍·면·동 단위 지역 조건']
        notes.append('읍·면 단위 거주 조건 확인 필요')

    if version >= 2:
        if row['대학원전용']:
            return False, ['대학원생 대상']
        if row['신입생전용'] and p['학년'] != 1:
            return False, ['신입생 대상']
        if row['제외자격']:
            return False, [f'{row["제외자격"]} 조건']
        univs = _split(row['특정대학'])
        if univs:
            school = p.get('학교', '').replace(' ', '')
            if not school or not any(school in u or u in school for u in univs):
                return False, [f'{", ".join(univs[:3])} 재학생 대상']
        q_region = _split(row['자격속지역'])
        if q_region and p['시도'] not in q_region:
            return False, [f'{",".join(q_region)} 소재·거주 조건']
        have = user_status(p)
        for group in required_groups(row['요구자격']):
            if not (set(group) & have):
                return False, [f'{"/".join(group)} 대상']
        for t in _split(row['우선선발']):
            notes.append(f'{t} 우선 선발')

    if row['추천필요여부_상태'] == '조건있음':
        notes.append('추천서 필요')
    return True, notes


# ---------------------------------------------------------------- 2. 유사도 순위화
class Recommender:
    def __init__(self, df, version=2):
        self.df = df.reset_index(drop=True)
        self.version = version
        self.vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 3), min_df=2, sublinear_tf=True)
        self.X = self.vec.fit_transform(self.df['문서'])

    def similarity(self, text):
        return cosine_similarity(self.vec.transform([text]), self.X).ravel()

    def recommend(self, p, top_n=10, include_closed=True, include_loan=False, types=None):
        res = self.df.copy()
        if not include_loan:
            res = res[res['상품구분'] == '장학금']
        if not include_closed:
            res = res[res['모집상태'] != '마감']
        if types:
            res = res[res['유형_예측'].isin(types)]
        checks = res.apply(lambda r: check_eligibility(r, p, self.version), axis=1)
        res['지원가능'] = [c[0] for c in checks]
        res['확인필요'] = [c[1] for c in checks]
        res = res[res['지원가능']].copy()

        res['유사도'] = self.similarity(p['관심'])[res.index]
        local = ~res['거주지역'].isin(['전국', '확인필요'])
        # 점수 = 유사도 − 확인필요 수×0.02 + 내 지역 장학금 0.05 + 모집중 0.03
        res['점수'] = (res['유사도'] - res['확인필요'].str.len() * 0.02
                     + local * 0.05 + (res['모집상태'] == '모집중') * 0.03)
        res = res.sort_values('점수', ascending=False).head(top_n)
        res['추천이유'] = res.apply(lambda r: make_reason(r, p), axis=1)
        return res

    def recommend_keyword(self, p, top_n=10):
        """비교용 베이스라인: 자격 확인 없이 관심 키워드 포함 개수로만 순위"""
        words = [w for w in re.split(r'[\s,]+', p['관심']) if w]
        res = self.df[self.df['상품구분'] == '장학금'].copy()
        res['유사도'] = res['문서'].apply(lambda t: sum(w in t for w in words))
        return res.sort_values('유사도', ascending=False, kind='stable').head(top_n)


# ---------------------------------------------------------------- 3. 추천 이유
def make_reason(row, p):
    parts = []
    t = row.get('유형_예측', row['학자금유형구분'])
    if t and t not in ('해당없음', '기타'):
        parts.append(f'{t} 유형 장학금')
    if row['거주지역'] == '전국':
        parts.append('지역 제한이 없음')
    elif row['거주시군구']:
        parts.append(f'{row["거주시군구"]} 거주자 대상')
    elif row['거주지역'] != '확인필요':
        parts.append(f'{p["시도"]} 지역 대상')
    if pd.notna(row['최소학점']):
        parts.append(f'학점 기준 {row["최소학점"]} 이상을 충족함')
    matched = sorted({t for g in required_groups(row.get('요구자격', '')) for t in g} & user_status(p))
    if matched:
        parts.append(f'{"/".join(matched)} 자격에 해당함')
    support = str(row['지원내역 상세내용']).replace('·', '').strip().split('\n')[0][:40]
    reason = (', '.join(parts) + '. ' if parts else '') + f'지원 내용: {support}'
    prefix = f'[모집중 D-{int(row["D_day"])}] ' if row['모집상태'] == '모집중' else f'[매년 {int(row["모집월"])}월경 모집] '
    return prefix + reason


def make_reason_llm(row, p, model='claude-haiku-5-5'):
    """선택 기능: ANTHROPIC_API_KEY가 있으면 LLM으로 두 문장 설명, 없거나 실패하면 템플릿"""
    key = os.environ.get('ANTHROPIC_API_KEY')
    if not key:
        return make_reason(row, p)
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        prompt = (f'대학생 프로필: {p}\n장학금: {row["상품명"]} / {row["운영기관명"]}\n'
                  f'지원내역: {row["지원내역 상세내용"]}\n자격: {str(row["특정자격 상세내용"])[:300]}\n'
                  '이 학생에게 이 장학금을 추천하는 이유를 한국어 두 문장으로 써 줘.')
        msg = client.messages.create(model=model, max_tokens=200, messages=[{'role': 'user', 'content': prompt}])
        return msg.content[0].text
    except Exception:
        return make_reason(row, p)
