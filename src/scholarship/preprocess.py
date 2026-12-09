"""
원본 CSV(한국장학재단 학자금지원정보) → 추천에 쓰는 정제 데이터

v1(기말 제출판)의 전처리에 더해 v2에서 다음을 추가했다.
- 특정자격 문장에서 '요구 자격 태그' 추출 (북한이탈, 다문화, 장애, 종교·종친 등)
- 대학원 전용 / 신입생 전용 / 4년제 전용 / 특정 대학 재학생 전용 판별
- 특정자격 문장 안에 적힌 지역 조건 (예: '부산 소재 대학 재학생')
- 읍·면·동 단위 또는 '발전소 주변지역' 같은 좁은 지역 조건
"""
import re
import numpy as np
import pandas as pd

from .config import REFERENCE_DATE, MAJORS

DETAIL_COLS = ['성적기준 상세내용', '소득기준 상세내용', '특정자격 상세내용',
               '지역거주여부 상세내용', '추천필요여부 상세내용']

GRADE_MAP = {1: ['대학신입생', '대학2학기'], 2: ['대학3학기', '대학4학기'],
             3: ['대학5학기', '대학6학기'], 4: ['대학7학기', '대학8학기이상']}

REGIONS = {
    '서울': r'서울', '부산': r'부산', '대구': r'대구', '인천': r'인천', '광주': r'광주(?!군)|광산',
    '대전': r'대전', '울산': r'울산', '세종': r'세종(?!대)', '경기': r'경기(?!대)',
    '강원': r'강원', '충북': r'충북|충청북도', '충남': r'충남|충청남도',
    '전북': r'전북|전라북도', '전남': r'전남|전라남도', '경북': r'경북|경상북도',
    '경남': r'경남|경상남도', '제주': r'제주',
}

SGG_PATTERN = re.compile(r'([가-힣]{1,4}(?:시|군|구))(?=[에의내로으 ,·)/]|관내|민|청|장학|인재|인(?=\s)|$)')
SGG_STOP = {'공고시', '신청시', '선발시', '지원시', '입학시', '졸업시', '해당시', '필요시', '제출시',
            '추천시', '등록시', '재학시', '수혜시', '지급시', '합격시', '지역구', '특별시', '광역시', '도시', '당시'}

EMD_PATTERN = re.compile(r'([가-힣0-9]{1,5}(?:읍|면|동))(?=에|내|민|\s|\(|$)')
EMD_STOP = {'관내', '이면', '전면', '측면', '방면', '주민', '활동', '운동', '공동', '행동', '이동', '자동',
            '변동', '연동', '동동', '면면', '계속동', '노동', '아동', '생활동', '봉사활동'}

# ---------------------------------------------------------------- 요구 자격 태그
# 사용자가 체크하면 충족할 수 있는 자격
STATUS_PATTERNS = {
    '북한이탈': r'탈북|북한이탈',
    '다문화': r'다문화',
    '장애': r'장애(?!물)',
    '국가유공·보훈': r'유공자|보훈|독립유공',
    '산업재해 가정': r'산업재해|산재',
    '군인·군무원 자녀': r'현역 군인|군인 및|군무원|장병|제대군인',
    '다자녀': r'다자녀|3자녀|세 자녀|셋째',
    '한부모·조손': r'한부모|조손|조부모|소년소녀',
    '기초·차상위': r'기초생활|수급자|수급권자|차상위',
    '저소득·가정형편': r'저소득|가정형편|생활이 어려운|어려운 가정|생활여건이 어려|경제적으로 어려',
    '대회 입상 경력': r'입상|수상자|대회에서|국가대표',
}
# 일반 학생이 충족하기 어려운 자격 (해당하면 추천에서 제외)
RESTRICTED_PATTERNS = {
    '종교·종친': r'[가-힣]{2,4}씨(?=\s|$|\(|,|·)|본관|종친|문중|애종심|종사에 기여|직계손|(?<!동)교인(?!재)|(?<!출)신자|종립학교|신심|신앙|(?<!출)신학|감리교|교회',
    '특정 소속·직업': r'재직 중인 직원|임직원|조합원|통장 자녀|채무조정|성실상환자|발전소|협력사|향우회|향우자녀|출신 향우|유가족|유족|순직|기숙사 26년|입사 중',
    '외국인 유학생': r'개발도상국|DAC|외국인 유학생만',
    '농어업 계열': r'농식품계열|농업계|수산계|영농|청년창업농|어업인',
}

GENERIC_UNIV = {'전문대', '전문대학', '대학교', '국내대학', '일반대학', '해외대학', '외국대학', '우수대학',
                '관내대학', '도내대학', '관외대학', '군내대학', '군외대학', '정규대학', '4년제대학', '산업대학',
                '교육대학', '방송통신대학', '사이버대학', '원격대학', '기술대학', '우수대', '종합대학',
                '우수대학교', '지정대학', '년제대학', '소재대학교', '지역대', '시각장애대', '배려계층대',
                '탈북대', '매입임대', '경영대학', '미술대학교'}
UNIV_PATTERN = re.compile(r'([가-힣]{2,10}(?:대학교|대학|대))(?=\s*(?:학부|재학|체육|학생|/|\)|$|[가-힣/]+\s*전공))')


def text_status(x):
    s = str(x).strip()
    if re.fullmatch(r'[○\s]*해당\s*없음', s):
        return '조건없음'
    if '기관확인필요' in s or s.startswith('※ 자세한 사항은'):
        return '확인필요'
    return '조건있음'


def chunks(text):
    """'○' 기호 단위로 문장을 나눔"""
    return [c.strip() for c in re.split(r'[○\n]', str(text)) if c.strip()]


def extract_tags(text, patterns):
    """
    문장(○ 단위)별로 태그를 뽑는다.
    - 한 문장 안의 태그들은 '하나만 충족하면 됨'(OR), 문장끼리는 '모두 충족'(AND)
    - 문장에 '우선'이 있으면 우선선발, '또는/이거나/혹은'이 있으면 다른 길도 있으므로 요구하지 않음
    반환: (요구 그룹 리스트, 우선선발 태그 리스트)
    """
    groups, preferred = [], set()
    for c in chunks(text):
        found = sorted(tag for tag, p in patterns.items() if re.search(p, c))
        if not found:
            continue
        if '우선' in c or re.search(r'또는|이거나|혹은', c) and len(found) == 1:
            preferred.update(found)
        else:
            groups.append(found)
    required = {t for g in groups for t in g}
    return groups, sorted(preferred - required)


def encode_groups(groups):
    """[['다문화','장애'], ['대회 입상 경력']] → '다문화|장애;대회 입상 경력'"""
    return ';'.join('|'.join(g) for g in dict.fromkeys(tuple(g) for g in groups))


def find_regions(text):
    return [r for r, p in REGIONS.items() if re.search(p, str(text))]


def find_sgg(*texts):
    for t in texts:
        found = [m for m in SGG_PATTERN.findall(str(t)) if m not in SGG_STOP and len(m) >= 2]
        if found:
            return found[0]
    return ''


def has_emd(text, name=''):
    s = str(text) + ' ' + str(name)
    if re.search(r'주변\s*지역|주변영향지역', s):
        return True
    return any(m not in EMD_STOP and len(m) >= 2 for m in EMD_PATTERN.findall(s))


def extract_gpa(text):
    s = re.sub(r'\(4\.3[^)]*\)', '', str(text))
    m = re.search(r'(?<![\d.])([1-4]\.\d{1,2})\s*(?:점)?\s*(?:이상|↑)', s)
    v = float(m.group(1)) if m else np.nan
    return v if v <= 4.5 else np.nan


def extract_percentile(text):
    m = re.search(r'백분위\s*(?:점수)?\s*(\d{2,3})\s*점?', str(text))
    v = float(m.group(1)) if m else np.nan
    return v if v <= 100 else np.nan


def extract_median_income(text):
    m = re.search(r'중위소득\s*(\d{2,3})\s*%', str(text))
    return float(m.group(1)) if m else np.nan


def extract_income_level(text):
    m = re.search(r'(\d{1,2})\s*구간\s*(?:이하|이내|까지)', str(text))
    v = float(m.group(1)) if m else np.nan
    return v if v <= 10 else np.nan


def only_graduate(text):
    s = str(text).replace('전문대학원', '대학원')
    return bool(re.search(r'대학원|석사|박사|석ㆍ박사', s)) and not re.search(r'학부|대학생|대학교|대학\(교\)|대학 재학|전문대|대학에 재학', s)


def only_freshman(text):
    s = str(text)
    return bool(re.search(r'신입생|입학 예정|입학예정|진학 예정|진학예정|응시', s)) and not re.search(
        r'재학생|재학 중|재학중|[2-4]학년|재\(입\)학|입\)학|재학\)|편입', s)


def only_4year(text):
    s = str(text)
    return bool(re.search(r'4년제', s)) and not re.search(r'전문대|2년제|2~4년제|234년제|2·3·4년제|및 전문', s)


def specific_univ(text):
    """'○○대학교 재학생'처럼 특정 학교 학생만 받는 장학금의 학교 이름"""
    names = []
    for c in chunks(text):
        if re.search(r'제외|우선|평가 순위|등\)', c):
            continue
        for m in UNIV_PATTERN.findall(c):
            key = m.replace(' ', '')
            if (key in GENERIC_UNIV or key.endswith(('전문대', '전문대학', '전문대학교', '기능대학'))
                    or re.match(r'^(국내|해외|국외|관내|도내|군내|군외|관외|일반|정규|외국|비|공공|사이버|방통)', key)
                    or re.search(r'(공과|약학|의과|사범|인문|자연과학|예술)대학$', key)):
                continue
            names.append(m)
    return ','.join(dict.fromkeys(names))


def region_in_qualification(text):
    """특정자격 문장 안의 지역 조건 (예: '부산 소재 대학 재학생', '세종시 관내 대학교')"""
    found = []
    for c in chunks(text):
        if re.search(r'소재|관내|거주|주소|출신|출생|내 대학', c):
            found += find_regions(c)
    return ','.join(dict.fromkeys(found))


# ---------------------------------------------------------------- 전체 파이프라인
def build_clean(raw: pd.DataFrame, today=REFERENCE_DATE) -> pd.DataFrame:
    today = pd.Timestamp(today)
    df = raw.copy()

    for c in DETAIL_COLS:
        df[c.replace(' 상세내용', '') + '_상태'] = df[c].map(text_status)

    # 원문(○ 기호 포함)으로 태그를 먼저 뽑고, 화면용 문자열은 정리
    qual = df['특정자격 상세내용'].astype(str) + ' ○ ' + df['상품명'].astype(str)
    tags = qual.map(lambda t: extract_tags(t, STATUS_PATTERNS))
    df['요구자격'] = tags.map(lambda x: encode_groups(x[0]))
    df['우선선발'] = tags.map(lambda x: ','.join(x[1]))
    df['제외자격'] = qual.map(lambda t: ','.join(sorted({x for g in extract_tags(t, RESTRICTED_PATTERNS)[0] for x in g})))
    df['대학원전용'] = qual.map(only_graduate)
    df['신입생전용'] = df['특정자격 상세내용'].map(only_freshman)
    df['4년제전용'] = df['특정자격 상세내용'].map(only_4year)
    df['특정대학'] = df['특정자격 상세내용'].map(specific_univ)
    df['자격속지역'] = df['특정자격 상세내용'].map(region_in_qualification)
    df['읍면동제한'] = [has_emd(t, n) for t, n in zip(df['지역거주여부 상세내용'], df['상품명'])]

    for c in [c for c in df.columns if c.endswith('상세내용')]:
        df[c] = df[c].astype(str).str.replace('○', '\n· ', regex=False).str.strip()

    # 날짜
    df['모집시작일'] = pd.to_datetime(df['모집시작일'], errors='coerce')
    df['모집종료일'] = pd.to_datetime(df['모집종료일'], errors='coerce')
    df = df[df['모집종료일'] >= '2026-01-01'].copy()
    df['모집상태'] = np.select([(df['모집시작일'] <= today) & (today <= df['모집종료일']), df['모집시작일'] > today],
                           ['모집중', '모집예정'], '마감')
    df['D_day'] = (df['모집종료일'] - today).dt.days
    df['모집월'] = df['모집시작일'].dt.month

    # 학년 · 전공 · 대학 구분 인코딩
    no_grade = df['학년구분'].str.contains('해당없음|제한없음')
    for g, keys in GRADE_MAP.items():
        df[f'학년_{g}'] = no_grade | df['학년구분'].str.contains('|'.join(keys))
    no_major = df['학과구분'].str.contains('해당없음|제한없음')
    for m in MAJORS:
        df[f'전공_{m}'] = no_major | df['학과구분'].str.contains(m)
    df['특정학과_확인필요'] = df['학과구분'].str.contains('특정학과')
    no_univ = df['대학구분'].str.contains('해당없음|제한없음')
    df['대학_4년제'] = no_univ | df['대학구분'].str.contains('4년제')
    df['대학_전문대'] = (no_univ | df['대학구분'].str.contains('전문대')) & ~df['4년제전용']
    df['특정대학_확인필요'] = df['대학구분'].str.contains('특정대학')

    # 성적 · 소득 숫자 추출
    df['최소학점'] = df['성적기준 상세내용'].map(extract_gpa)
    df['최소백분위'] = df['성적기준 상세내용'].map(extract_percentile)
    df['최대중위소득'] = df['소득기준 상세내용'].map(extract_median_income)
    df['최대소득구간'] = df['소득기준 상세내용'].map(extract_income_level)

    # 거주 지역
    def get_region(row):
        local_qual = '관내' in str(row['특정자격 상세내용']) and find_sgg(row['운영기관명'])
        if row['지역거주여부_상태'] == '조건없음' and row['학자금유형구분'] != '지역연고' and not local_qual:
            return '전국'
        found = find_regions(row['지역거주여부 상세내용']) or find_regions(row['운영기관명'])
        return ','.join(found) if found else '확인필요'

    df['거주지역'] = df.apply(get_region, axis=1)
    local = df['거주지역'] != '전국'
    df['거주시군구'] = ''
    df.loc[local, '거주시군구'] = df[local].apply(lambda r: find_sgg(r['지역거주여부 상세내용'], r['운영기관명']), axis=1)
    need = (df['거주지역'] == '확인필요') & (df['거주시군구'] != '')
    df.loc[need, '거주지역'] = '시군구'
    return df.reset_index(drop=True)


def load_raw(path):
    return pd.read_csv(path, encoding='cp949')
