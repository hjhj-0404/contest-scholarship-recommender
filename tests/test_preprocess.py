import pandas as pd

from scholarship.preprocess import (encode_groups, extract_gpa, extract_income_level, extract_median_income,
                                    extract_tags, has_emd, only_freshman, only_graduate, specific_univ,
                                    text_status, STATUS_PATTERNS, RESTRICTED_PATTERNS)


def test_text_status():
    assert text_status('해당없음') == '조건없음'
    assert text_status('○ 해당없음') == '조건없음'
    assert text_status('※ 기관확인필요') == '확인필요'
    assert text_status('○ 평균 3.0 이상') == '조건있음'


def test_number_extraction():
    assert extract_gpa('○ 1학기 성적 평균 2.75 이상인 자 (4.3만점은 2.6이상)') == 2.75
    assert pd.isna(extract_gpa('○ 성적 우수자'))
    assert extract_median_income('○ 기준 중위소득 100% 이하') == 100
    assert extract_income_level('○ 학자금 지원구간 3구간 이하') == 3


def test_tags_or_within_sentence_and_across():
    groups, pref = extract_tags('○ 장애학생 ○ 예·체능대회에서 입상한 경력', STATUS_PATTERNS)
    assert groups == [['장애'], ['대회 입상 경력']]          # 문장끼리는 모두 충족(AND)
    groups, _ = extract_tags('○ 한부모가정/조부모가정 다문화가정 장애인가정', STATUS_PATTERNS)
    assert groups == [['다문화', '장애', '한부모·조손']]     # 한 문장 안은 하나만(OR)
    assert encode_groups([['다문화', '장애'], ['대회 입상 경력']]) == '다문화|장애;대회 입상 경력'


def test_priority_is_not_required():
    groups, pref = extract_tags('○ 대학교 정규 학기생 가정형편이 어려운 자 우선 선발', STATUS_PATTERNS)
    assert groups == [] and pref == ['저소득·가정형편']


def test_restricted_patterns_avoid_false_positive():
    assert extract_tags('○ 보호시설출신자 자녀', RESTRICTED_PATTERNS)[0] == []     # '출신자' ≠ '신자'
    assert extract_tags('○ 세례교인 이상', RESTRICTED_PATTERNS)[0] == [['종교·종친']]


def test_course_and_school_rules():
    assert only_graduate('○ 국내 고전번역 관련 학과 석ㆍ박사과정 재학생')
    assert only_graduate('○ 대한민국 법학전문대학원에 재학 중인 자')
    assert not only_graduate('○ 대학교 또는 대학원 재학생')
    assert only_freshman('○ 2026학년도 수시/정시 응시 대학 신입생')
    assert not only_freshman('○ 신입생 및 재학생')
    assert specific_univ('○ 한국체육대학교 재학생 중 총장 추천') == '한국체육대학교'
    assert specific_univ('○ 국내 대학 재학생') == ''


def test_narrow_region():
    assert has_emd('○ 공고일 현재 1년 이상 금왕읍에 거주하고 있는 읍민')
    assert has_emd('○ 공고일 현재 영주2동에 주소를 두고')
    assert not has_emd('○ 공고일 현재 성남시에 2년 이상 거주')
