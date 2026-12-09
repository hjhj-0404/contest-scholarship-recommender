"""
원본 CSV → 전처리 → 유형 분류 → 서비스용 CSV 를 한 번에 만듭니다.
실행: python scripts/build_dataset.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from scholarship.classifier import add_predicted_type, compare_models
from scholarship.config import CLEAN_CSV, MODEL_CSV, RAW_CSV
from scholarship.preprocess import build_clean, load_raw


def main():
    raw = load_raw(RAW_CSV)
    clean = build_clean(raw)
    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(CLEAN_CSV, index=False, encoding='utf-8-sig')
    print(f'전처리: {raw.shape[0]}행 × {raw.shape[1]}열 → {clean.shape[0]}행 × {clean.shape[1]}열')

    result, best, _ = compare_models(clean)
    print('\n유형 분류 모델 비교')
    print(result.to_string(index=False))

    final = add_predicted_type(clean, best)
    final.to_csv(MODEL_CSV, index=False, encoding='utf-8-sig')
    print(f'\n저장: {MODEL_CSV.relative_to(MODEL_CSV.parents[2])}')


if __name__ == '__main__':
    main()
