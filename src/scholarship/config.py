"""경로와 공통 상수"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
RAW_CSV = DATA / 'raw' / 'scholarship_raw.csv'
CLEAN_CSV = DATA / 'processed' / 'scholarship_clean.csv'
MODEL_CSV = DATA / 'processed' / 'scholarship_model.csv'
PROFILES_CSV = DATA / 'profiles.csv'
EVAL_DIR = DATA / 'evaluation'
FIG_DIR = ROOT / 'docs' / 'images'

# 서비스 '오늘' 기준일 (데이터 기준일 2026-11-10 이후 고정값, 바꾸려면 여기만 수정)
REFERENCE_DATE = '2026-12-09'

MAJORS = ['공학계열', '교육계열', '사회계열', '예체능계열', '의약계열', '인문계열', '자연계열']
SIDO = ['서울', '부산', '대구', '인천', '광주', '대전', '울산', '세종', '경기',
        '강원', '충북', '충남', '전북', '전남', '경북', '경남', '제주']
TYPES = ['지역연고', '성적우수', '특기자', '소득구분']

# 사용자가 가질 수 있는 특수 자격 (화면 체크박스와 같은 이름)
SPECIAL_STATUS = ['기초·차상위', '다자녀', '한부모·조손', '다문화', '장애', '국가유공·보훈',
                  '북한이탈', '산업재해 가정', '군인·군무원 자녀', '대회 입상 경력']
