"""기대값(평균 R) 예측 모델: 학습 구간에서만 맞추고, 이후 구간에서 상위/하위 절반의 평균 R 을 비교.

모델 후보
- ols_k: 지표 k개(학습 구간 백분위로 변환)에 대해 R(-1.5~10으로 자름)을 선형회귀
- tree: 얕은 결정트리 (최소 잎 60건)
- 비교 기준: 같은 수의 거래를 무작위로 나눴을 때의 상위-하위 차이 분포 (부트스트랩 1000회)
"""
import numpy as np
import pandas as pd

import bt_ev as E

SETS = {
    "구조(손절폭·변동성)": ["stop_pct", "atrp", "last_contr"],
    "과열(1개월·52주고점)": ["ret21", "hi52p"],
    "RS·업종": ["rs", "sc_sector"],
    "모두": ["stop_pct", "atrp", "last_contr", "ret21", "hi52p", "rs", "sc_sector", "depth", "dist", "rr"],
}


def pct_rank(train, col):
    s = np.sort(train[col].dropna().values)
    return lambda v: np.searchsorted(s, v) / max(len(s), 1)


def fit_predict(train, test, feats):
    tf = {f: pct_rank(train, f) for f in feats}
    Xtr = np.column_stack([tf[f](train[f].fillna(train[f].median()).values) for f in feats] + [np.ones(len(train))])
    Xte = np.column_stack([tf[f](test[f].fillna(train[f].median()).values) for f in feats] + [np.ones(len(test))])
    lam = 5.0   # 능선 회귀(과적합 억제)
    A = Xtr.T @ Xtr + lam * np.diag([1] * len(feats) + [0])
    b = np.linalg.solve(A, Xtr.T @ train["Rw"].values)
    return Xte @ b, dict(zip(feats, np.round(b[:-1], 2)))


def spread(test, pred):
    hi = pred >= np.median(pred)
    return test["R_E5"].values[hi].mean(), test["R_E5"].values[~hi].mean()


def null_sd(test, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    r = test["R_E5"].values
    d = []
    for _ in range(n):
        m = rng.permutation(len(r)) < len(r) // 2
        d.append(r[m].mean() - r[~m].mean())
    return np.std(d)


def main():
    x = E.dataset("US")
    splits = [("학습->검증", ["학습"], "검증"), ("학습->참고", ["학습"], "참고"), ("학습+검증->참고", ["학습", "검증"], "참고")]
    for name, feats in SETS.items():
        print(f"\n## {name}")
        for sn, tr, te in splits:
            train, test = x[x.period.isin(tr)], x[x.period == te]
            pred, coef = fit_predict(train, test, feats)
            h, l = spread(test, pred)
            print(f"  {sn:14s} 상위절반 {h:+.2f}R / 하위절반 {l:+.2f}R  차이 {h - l:+.2f} (무작위 표준편차 {null_sd(test):.2f})  계수 {coef}")


if __name__ == "__main__":
    main()
