"""가상 프로필로 추천 결과를 평가하는 함수"""
import numpy as np
import pandas as pd

from .recommender import check_eligibility


def read_profiles(path):
    p = pd.read_csv(path, encoding='utf-8-sig').fillna({'시군구': '', '학교': '', '특수자격': ''})
    out = []
    for _, r in p.iterrows():
        d = r.to_dict()
        d['특수자격'] = [x for x in str(d.get('특수자격', '')).split(',') if x]
        out.append(d)
    return out


def auto_metrics(recs, p):
    """자격 충족률·유형 일치율·적합률 (상위 N개 기준, v2 자격 규칙으로 판정)"""
    elig = [check_eligibility(r, p, version=2)[0] for _, r in recs.iterrows()]
    match = (recs['유형_예측'] == p['관심유형']).tolist()
    return np.mean(elig), np.mean(match), np.mean([e and m for e, m in zip(elig, match)])


def top5_table(rec, profiles, methods):
    """방식별 상위 5개 추천 목록 (판정 시트를 만들 때 사용)"""
    rows = []
    for i, p in enumerate(profiles, 1):
        for name, fn in methods.items():
            for rank, (_, r) in enumerate(fn(p).iterrows(), 1):
                rows.append({'프로필': i, '관심': p['관심'], '방식': name, '순위': rank,
                             '상품명': r['상품명'], '운영기관명': r['운영기관명'],
                             '지역조건': str(r['지역거주여부 상세내용'])[:150],
                             '특정자격': str(r['특정자격 상세내용'])[:200]})
    return pd.DataFrame(rows)


def attach_judgments(table, *judgment_frames):
    """(프로필, 상품명, 운영기관명)이 같은 기존 판정을 붙임. 없으면 적합=NaN"""
    j = pd.concat(judgment_frames)[['프로필', '상품명', '운영기관명', '적합', '판정이유']]
    j = j.drop_duplicates(['프로필', '상품명', '운영기관명'])
    return table.merge(j, on=['프로필', '상품명', '운영기관명'], how='left')
