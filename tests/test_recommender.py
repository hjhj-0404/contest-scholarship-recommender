import pandas as pd
import pytest

from scholarship.config import MODEL_CSV
from scholarship.recommender import PROFILE_EXAMPLE, Recommender, check_eligibility, load_data, user_status


def base_row(**kw):
    row = {f'학년_{g}': True for g in range(1, 5)}
    row.update({f'전공_{m}': True for m in ['공학계열', '교육계열', '사회계열', '예체능계열', '의약계열', '인문계열', '자연계열']})
    row.update({'특정학과_확인필요': False, '대학_4년제': True, '대학_전문대': True, '특정대학_확인필요': False,
                '최소학점': float('nan'), '성적기준_상태': '조건없음', '최대소득구간': float('nan'),
                '최대중위소득': float('nan'), '소득기준_상태': '조건없음', '거주지역': '전국', '거주시군구': '',
                '읍면동제한': False, '대학원전용': False, '신입생전용': False, '제외자격': '', '특정대학': '',
                '자격속지역': '', '요구자격': '', '우선선발': '', '추천필요여부_상태': '조건없음'})
    row.update(kw)
    return pd.Series(row)


P = dict(PROFILE_EXAMPLE)   # 경기 성남시 · 전문대 2학년 · 공학 · 3.8 · 소득 4구간


def test_open_scholarship_is_eligible():
    assert check_eligibility(base_row(), P) == (True, [])


@pytest.mark.parametrize('kw, reason', [
    ({'최소학점': 4.0}, '학점'),
    ({'최대소득구간': 3.0}, '소득'),
    ({'거주지역': '부산'}, '부산'),
    ({'거주지역': '경기', '거주시군구': '용인시'}, '용인시'),
    ({'대학원전용': True}, '대학원'),
    ({'신입생전용': True}, '신입생'),
    ({'제외자격': '종교·종친'}, '종교'),
    ({'특정대학': '한국체육대학교'}, '재학생'),
    ({'자격속지역': '부산'}, '부산'),
    ({'요구자격': '다문화'}, '다문화'),
    ({'요구자격': '장애;대회 입상 경력'}, '장애'),
])
def test_exclusion_rules(kw, reason):
    ok, notes = check_eligibility(base_row(**kw), P)
    assert not ok and reason in notes[0]


def test_special_status_satisfies_requirement():
    p = {**P, '특수자격': ['다문화']}
    assert check_eligibility(base_row(요구자격='다문화|장애'), p)[0]
    assert check_eligibility(base_row(요구자격='저소득·가정형편'), P)[0]   # 소득 4구간 → 저소득 충족(가정)
    assert '기초·차상위' in user_status({**P, '소득구간': 0})


def test_version1_ignores_new_rules():
    assert check_eligibility(base_row(대학원전용=True), P, version=1)[0]


@pytest.mark.skipif(not MODEL_CSV.exists(), reason='python scripts/build_dataset.py 먼저 실행')
def test_recommend_returns_only_eligible():
    rec = Recommender(load_data(MODEL_CSV))
    res = rec.recommend(P, top_n=10)
    assert 0 < len(res) <= 10
    assert all(check_eligibility(r, P)[0] for _, r in res.iterrows())
