"""장학금 유형 분류 (TF-IDF + 선형 SVM, 로지스틱 회귀·나이브 베이즈와 비교)"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from .config import TYPES

TEXT_COLS = ['상품명', '성적기준 상세내용', '소득기준 상세내용', '지역거주여부 상세내용', '특정자격 상세내용']


def make_text(df):
    return df[TEXT_COLS].astype(str).agg(' '.join, axis=1)


def tfidf():
    # 한국어는 띄어쓰기·조사 변화가 많아 글자 2~3개 단위 n-gram 사용
    return TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 3), min_df=2, sublinear_tf=True)


def candidate_models():
    return {
        '선형 SVM': make_pipeline(tfidf(), LinearSVC(class_weight='balanced')),
        '로지스틱 회귀': make_pipeline(tfidf(), LogisticRegression(max_iter=2000, class_weight='balanced')),
        '나이브 베이즈': make_pipeline(tfidf(), MultinomialNB()),
    }


def compare_models(df, seed=42):
    """유형이 확실한 장학금으로 세 모델을 비교하고 (결과표, 최고 모델, 평가 데이터)를 반환"""
    lab = df[df['학자금유형구분'].isin(TYPES)]
    X, y = make_text(lab), lab['학자금유형구분']
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rows, fitted = [], {}
    for name, model in candidate_models().items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        rows.append([name, accuracy_score(y_te, pred), f1_score(y_te, pred, average='macro'),
                     cross_val_score(model, X, y, cv=cv, scoring='f1_macro').mean()])
        fitted[name] = model
    result = pd.DataFrame(rows, columns=['모델', '정확도', 'Macro F1', '5-fold Macro F1']).round(3)
    best = result.sort_values('Macro F1', ascending=False).iloc[0]['모델']
    return result, fitted[best], (X_te, y_te)


def add_predicted_type(df, model):
    """유형이 '해당없음'·'기타'인 장학금에 예측 유형을 붙임"""
    out = df.copy()
    unknown = out['학자금유형구분'].isin(['해당없음', '기타'])
    out['유형_예측'] = out['학자금유형구분']
    out.loc[unknown, '유형_예측'] = model.predict(make_text(out[unknown]))
    return out
