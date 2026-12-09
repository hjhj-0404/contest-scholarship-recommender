"""
대학생 맞춤 장학금 추천 서비스 (Streamlit)
실행: streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

from scholarship.config import MAJORS, MODEL_CSV, SIDO, SPECIAL_STATUS, TYPES
from scholarship.recommender import Recommender, load_data

st.set_page_config(page_title='대학생 맞춤 장학금 추천', page_icon='🎓', layout='wide')


@st.cache_resource
def get_recommender():
    return Recommender(load_data(MODEL_CSV))


if not MODEL_CSV.exists():
    st.error('data/processed/scholarship_model.csv가 없습니다. 먼저 `python scripts/build_dataset.py`를 실행하세요.')
    st.stop()

rec = get_recommender()

# ------------------------------------------------------------ 사이드바: 프로필
st.sidebar.header('📝 내 프로필')
univ = st.sidebar.radio('대학 구분', ['전문대', '4년제'], horizontal=True)
grade = st.sidebar.selectbox('학년', [1, 2, 3, 4], index=1)
major = st.sidebar.selectbox('전공 계열', MAJORS)
school = st.sidebar.text_input('학교 이름 (선택)', '', help='특정 학교 학생만 받는 장학금을 걸러낼 때 사용해요.').strip()
gpa = st.sidebar.slider('직전 학기 평점 (4.5 만점)', 0.0, 4.5, 3.5, 0.1)
income = st.sidebar.selectbox('학자금 지원구간 (소득 구간)', list(range(0, 11)), index=5,
                              help='0: 기초·차상위, 1~10구간 (한국장학재단 기준)')
sido = st.sidebar.selectbox('거주 시·도', SIDO, index=SIDO.index('서울'))
sgg = st.sidebar.text_input('거주 시·군·구 (예: 성남시, 음성군)', '').strip()
special = st.sidebar.multiselect('해당하는 자격 (선택)', SPECIAL_STATUS,
                                 help='다문화·장애·대회 입상 등 특정 자격이 필요한 장학금을 정확하게 걸러요.')
interest = st.sidebar.text_input('관심 키워드', '성적우수 생활비 지원')
types = st.sidebar.multiselect('원하는 장학금 유형 (선택)', TYPES)
include_closed = st.sidebar.checkbox('마감된 장학금도 보기 (다음 모집 예상)', value=True)
top_n = st.sidebar.slider('추천 개수', 5, 20, 10)

profile = {'전공계열': major, '학년': grade, '대학': univ, '학점': gpa, '소득구간': income,
           '시도': sido, '시군구': sgg, '학교': school, '특수자격': special, '관심': interest}

# ------------------------------------------------------------ 본문
st.title('🎓 대학생 맞춤 장학금 추천')
st.caption('지원 자격에 맞는 장학금만 골라 관심사와 가까운 순서로 추천합니다. '
           '데이터: 공공데이터포털 한국장학재단 학자금지원정보(대학생), 2026-11-10 기준')

tab1, tab2 = st.tabs(['① 맞춤 추천', '② 지금 모집 중인 장학금'])

with tab1:
    result = rec.recommend(profile, top_n=top_n, include_closed=include_closed, types=types or None)

    c1, c2, c3 = st.columns(3)
    c1.metric('추천 장학금', f'{len(result)}건')
    c2.metric('지금 모집 중', f'{(result["모집상태"] == "모집중").sum()}건')
    c3.metric('확인 필요 항목 있음', f'{(result["확인필요"].str.len() > 0).sum()}건')

    if result.empty:
        st.info('조건에 맞는 장학금이 없습니다. 유형 선택을 해제하거나 마감 장학금 보기를 켜 보세요.')

    for _, r in result.iterrows():
        with st.container(border=True):
            left, right = st.columns([4, 1])
            left.subheader(r['상품명'])
            left.write(f"**{r['운영기관명']}** · {r['유형_예측']} 유형")
            if r['모집상태'] == '모집중':
                right.error(f"모집중 D-{int(r['D_day'])}")
            else:
                right.info(f"매년 {int(r['모집월'])}월경 모집")
            right.caption(f"유사도 {r['유사도']:.2f}")

            st.write('💡 ' + r['추천이유'])
            if r['확인필요']:
                st.warning('⚠️ ' + ' · '.join(r['확인필요']))
            with st.expander('자격 조건 자세히 보기'):
                for label, col in [('성적 기준', '성적기준 상세내용'), ('소득 기준', '소득기준 상세내용'),
                                   ('지역 조건', '지역거주여부 상세내용'), ('특정 자격', '특정자격 상세내용'),
                                   ('지원 내용', '지원내역 상세내용'), ('선발 인원', '선발인원 상세내용')]:
                    st.markdown(f'**{label}**: {r[col]}')
            st.link_button('원문 홈페이지 열기', str(r['홈페이지 주소']))

with tab2:
    open_now = rec.df[rec.df['모집상태'] == '모집중'].sort_values('D_day')
    st.write(f'기준일에 모집 중인 장학금 **{len(open_now)}건** (자격 확인 전 전체 목록)')
    st.dataframe(open_now[['상품명', '운영기관명', '유형_예측', '거주지역', '모집종료일', 'D_day', '홈페이지 주소']],
                 hide_index=True, width='stretch',
                 column_config={'홈페이지 주소': st.column_config.LinkColumn('홈페이지'),
                                '모집종료일': st.column_config.DateColumn('마감일')})
