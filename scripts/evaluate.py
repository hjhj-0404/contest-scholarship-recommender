"""
저장된 LLM 판정 파일로 Precision@5를 다시 계산하고 비교 그래프를 그립니다.
실행: python scripts/evaluate.py
"""
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from scholarship.config import EVAL_DIR, FIG_DIR

font = {'Windows': 'Malgun Gothic', 'Darwin': 'AppleGothic'}.get(platform.system(), 'Noto Sans CJK JP')
plt.rc('font', family=font)
plt.rc('axes', unicode_minus=False)


def main():
    v1 = pd.read_csv(EVAL_DIR / 'llm_judgments_v1.csv', encoding='utf-8-sig')
    v2 = pd.read_csv(EVAL_DIR / 'llm_judgments_v2.csv', encoding='utf-8-sig')
    ho = pd.read_csv(EVAL_DIR / 'llm_judgments_holdout.csv', encoding='utf-8-sig')

    dev = {
        '키워드 일치': v1.loc[v1['방식'] == '키워드 일치', '적합'].mean(),
        'v1 (제출판)': v1.loc[v1['방식'] == '제안 방식', '적합'].mean(),
        'v2 (개선판)': v2['적합'].mean(),
    }
    hold = {
        '키워드 일치': ho.loc[ho['방식'] == '키워드', '적합'].mean(),
        'v1 (제출판)': ho.loc[ho['방식'] == 'v1', '적합'].mean(),
        'v2 (개선판)': ho.loc[ho['방식'] == 'v2', '적합'].mean(),
    }
    table = pd.DataFrame({'개발용 프로필 20명': dev, '새 프로필 6명 (검증)': hold}).round(2)
    print('Precision@5')
    print(table.to_string())

    print('\n부적합 이유 (개발용 프로필, v1 → v2)')
    reasons = pd.DataFrame({
        'v1': v1.loc[v1['방식'] == '제안 방식', '판정이유'].value_counts(),
        'v2': v2['판정이유'].value_counts(),
    }).fillna(0).astype(int)
    print(reasons.to_string())

    ax = table.T.plot(kind='bar', figsize=(8, 4.2), rot=0, color=['#bdbdbd', '#80b1d3', '#fb8072'])
    ax.set(title='추천 정확도 비교 (Precision@5, LLM 판정)', ylabel='추천 5개 중 적합 비율', ylim=(0, 0.8))
    for c in ax.containers:
        ax.bar_label(c, fmt='%.2f')
    ax.legend(loc='upper left')
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / 'precision_comparison.png', dpi=150)
    print(f'\n그래프 저장: docs/images/precision_comparison.png')


if __name__ == '__main__':
    main()
