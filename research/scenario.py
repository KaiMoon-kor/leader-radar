"""시나리오 묶음 연구. python research/scenario.py [US|KR]

결과를 보기 전에 정한 것
- 묶음(PRIOR)은 논리로만 정함. 다듬기는 앞 구간(1995~2010) 상관만 보고 하고, 뒤 구간(2011~)에서 시험.
- 유효 기준:
  T1 묶음이 진짜: 뒤 구간에서 묶음 안 상관 - 묶음 밖 상관이, 업종을 무작위로 섞은 묶음보다 큼 (p < 0.01)
  T2 힘이 맞음: 묶음의 시장 대비 월수익이 내세운 원인과 미리 적은 부호로 움직임 (앞·뒤 구간 모두 부호 일치, 뒤 구간 |t| > 2)
  T3 판정이 안정: 1등 시나리오가 바뀌는 간격(중앙값) 2개월 이상, 겹치지 않는 다음 3개월에도 상위 절반일 확률이 50% 보다 큼
  T4 설명력: 레이더 후보 중 시나리오에 속하는 비율이 지금 지도(36%)보다 큼
  T5 수익 예측력: 1등 시나리오의 다음 1·3·6개월 시장 대비 수익 (유효 조건 아님. 없으면 없다고 적음)
  T6 쏠림 확인용: 같은 시나리오 레이더 거래끼리 결과가 더 함께 움직임
"""
import sys

import numpy as np
import pandas as pd

import bt3
import narrative_cases as NC

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)

PRIOR = {
    "US": {
        "AI·하드웨어 투자": ["반도체", "반도체 장비 및 테스트", "통신 및 네트워킹", "컴퓨터 하드웨어", "전자 장비 및 부품", "전기 부품 및 장비", "중전기장비", "민자 발전 사업", "우라늄"],
        "소프트웨어·플랫폼": ["소프트웨어", "온라인 서비스", "IT 서비스 및 컨설팅", "핀테크", "기업 금융 서비스", "전문 정보 서비스"],
        "소비·경기 회복": ["주택 건설", "레스토랑 및 바", "여가 및 오락시설", "호텔, 모텔 및 크루즈 라인", "카지노 및 도박", "의류 및 액세서리 소매", "의류 및 액세서리", "기타 전문 소매",
                       "자동차 차량, 부품 및 서비스 소매", "가정용 가구", "백화점", "할인점", "항공사", "건설 자재 및 비품", "엔터테인먼트 제작"],
        "방어": ["전력 유틸리티", "복합 유틸리티", "천연가스 유틸리티", "수자원 유틸리티", "식품 가공", "식품 소매 및 유통", "무알콜 음료", "담배", "가정용 제품", "개인 생활 필수 용품",
               "의료 관리", "의료 시설 및 서비스", "의료 장비, 물품 및 유통", "손해보험", "복합보험 및 중개인", "재보험", "환경 서비스 및 장비"],
        "에너지·지정학": ["오일, 가스 탐사 및 생산", "통합 오일 및 가스", "오일 관련 서비스 및 장비", "오일, 가스 정제 및 마케팅", "오일 및 가스 시추", "오일 및 가스 수송 서비스", "해양 화물 및 물류", "항공우주 및 방위"],
        "금리·금융": ["은행", "생명 및 건강 보험", "투자 은행 및 중개 서비스", "소비자 대출"],
        "바이오·신약": ["생명 공학 및 의학 연구", "제약", "첨단 의료 장비 및 기술"],
        "산업·원자재": ["산업용 기계 및 장비", "중장비 및 차량", "철 및 강철", "특수 채굴 및 금속", "다각적 채굴", "상품 화학", "특수 화학제", "건설 및 엔지니어링", "건설 자재", "지상 화물 및 물류", "알루미늄"],
        "금·안전자산": ["금", "금 제외 귀금속 및 광물"],
    },
    "KR": {
        "AI·하드웨어 투자": ["반도체와반도체장비", "기술하드웨어와장비", "디스플레이", "전자와 전기제품"],
        "소프트웨어·플랫폼": ["소프트웨어와서비스", "미디어와엔터테인먼트"],
        "수출·경기": ["자본재", "소재", "에너지", "운송", "자동차와부품"],
        "금리·금융": ["은행", "보험", "증권", "다각화된금융"],
        "방어·내수": ["유틸리티", "전기통신서비스", "식품,음료,담배", "소매(유통)", "식품과기본식료품소매"],
        "소비재 수출": ["가정용품과개인용품", "내구소비재와의류", "호텔,레스토랑,레저등"],
        "바이오·신약": ["제약과생물공학", "건강관리장비와서비스"],
    },
}
# (원인 변수, 미리 적은 부호)
DRIVER = {
    "AI·하드웨어 투자": [("시장", 1)], "소프트웨어·플랫폼": [("금리", -1)], "소비·경기 회복": [("시장", 1), ("유가", -1)], "방어": [("시장", -1)],
    "에너지·지정학": [("유가", 1)], "금리·금융": [("금리", 1)], "바이오·신약": [("금리", -1)], "산업·원자재": [("구리", 1)], "금·안전자산": [("금값", 1)],
    "수출·경기": [("구리", 1)], "방어·내수": [("시장", -1)], "소비재 수출": [("시장", -1)],
}
TRAIN, TEST = ("1995-01", "2010-12"), ("2011-01", "2026-11")


def drivers(m):
    import yfinance as yf
    import bt3_data as B3
    from pathlib import Path
    import pickle
    f = Path("data/bt/scenario_drivers.pkl")
    if not f.exists():
        d = yf.download(["CL=F", "HG=F", "GC=F", "^TNX"], start="1990-01-01", auto_adjust=True, progress=False)["Close"]
        f.write_bytes(pickle.dumps(d))
    d = pickle.loads(f.read_bytes())
    ix = B3.indices()
    d = d.join(ix["GSPC" if m == "US" else "KOSPI"]["Close"].rename("mkt"), how="outer").ffill(limit=5)
    me = d.groupby(d.index.to_period("M")).last()
    lg = np.log(me.where(me > 0))
    return pd.DataFrame({"시장": lg["mkt"].diff(), "금리": me["^TNX"].diff(), "유가": lg["CL=F"].diff().clip(-.5, .5), "구리": lg["HG=F"].diff(), "금값": lg["GC=F"].diff()})


def excess(m):
    p = NC.panel(m)
    cum = p["cum"].drop(columns="_", errors="ignore")
    return cum.diff().where(p["n"] >= 3)


def stat(x, g, w):
    """묶음 안 평균 상관, 밖 평균 상관"""
    C = x.loc[w[0]:w[1]].corr(min_periods=60)
    inn, out = [], []
    names = [(i, k) for k, v in g.items() for i in v if i in C.columns]
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            c = C.at[names[a][0], names[b][0]]
            if np.isfinite(c):
                (inn if names[a][1] == names[b][1] else out).append(c)
    return np.mean(inn), np.mean(out), C, names


def refine(x, g):
    """앞 구간 상관만으로: 자기 묶음 평균 상관이 다른 묶음보다 낮으면 가장 맞는 묶음으로. 어디와도 0.05 미만이면 '개별'."""
    C = x.loc[TRAIN[0]:TRAIN[1]].corr(min_periods=60)
    g = {k: [i for i in v if i in x.columns] for k, v in g.items()}
    moves = []
    new = {k: list(v) for k, v in g.items()}
    for k, v in g.items():
        for i in v:
            sc = {}
            for k2, v2 in g.items():
                o = [j for j in v2 if j != i]
                sc[k2] = C.loc[i, o].mean() if i in C.index and o else np.nan
            s = pd.Series(sc).dropna()
            if not len(s) or C.loc[i].notna().sum() < 10:
                continue
            best = s.idxmax()
            if best != k and s[best] > s.get(k, -1) + 0.05:
                new[k].remove(i)
                new[best].append(i)
                moves.append(f"{i}: {k} {s.get(k, np.nan):+.2f} → {best} {s[best]:+.2f}")
            elif s.get(k, 0) < 0.05 and len(v) > 2:
                new[k].remove(i)
                moves.append(f"{i}: {k} {s.get(k, np.nan):+.2f} → 개별(묶이지 않음)")
    return {k: v for k, v in new.items() if v}, moves


def reg(y, X):
    d = pd.concat([y, X], axis=1).dropna()
    if len(d) < 40:
        return None
    A = np.column_stack([np.ones(len(d)), (d.iloc[:, 1:] / d.iloc[:, 1:].std()).values])
    b, *_ = np.linalg.lstsq(A, d.iloc[:, 0].values, rcond=None)
    e = d.iloc[:, 0].values - A @ b
    iv = np.linalg.inv(A.T @ A)
    V = iv @ (A.T * e ** 2) @ A @ iv
    return pd.DataFrame({"b": b[1:] * 100, "t": (b / np.sqrt(np.diag(V)))[1:]}, index=X.columns)


def score(x, g, win=3):
    """시나리오 점수 = 소속 업종들의 최근 win개월 시장 대비 수익 순위(0~1) 평균. 일치 = 순위 0.6 이상인 업종 비율."""
    r = x.rolling(win, min_periods=win).sum()
    rk = r.rank(axis=1, pct=True)
    s = pd.DataFrame({k: rk[v].mean(axis=1) for k, v in g.items()})
    a = pd.DataFrame({k: (rk[v] >= 0.6).sum(axis=1) / rk[v].notna().sum(axis=1).clip(lower=1) for k, v in g.items()})
    return s, a


def nw_t(y, lag):
    y = y.dropna().values
    if len(y) < 24:
        return np.nan
    e = y - y.mean()
    v = (e @ e) / len(y) + 2 * sum((1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / len(y) for k in range(1, lag + 1))
    return y.mean() / np.sqrt(v / len(y))


def main(m):
    x = excess(m)
    g0 = {k: [i for i in v if i in x.columns] for k, v in PRIOR[m].items()}
    miss = [i for v in PRIOR[m].values() for i in v if i not in x.columns]
    print(f"\n{'=' * 20} {m}  업종 {x.shape[1]} 중 배정 {sum(map(len, g0.values()))}  (자료 없음: {miss})")
    g, moves = refine(x, g0)
    print("앞 구간만 보고 옮긴 업종:", *moves, sep="\n  ")
    print("\n### T1 묶음 안/밖 상관")
    rng = np.random.default_rng(0)
    for nm, gg in (("처음 묶음", g0), ("다듬은 묶음", g)):
        for wn, w in (("앞", TRAIN), ("뒤", TEST)):
            i, o, C, names = stat(x, gg, w)
            lab = np.array([k for _, k in names])
            M = C.reindex(index=[a for a, _ in names], columns=[a for a, _ in names]).values
            iu = np.triu_indices(len(lab), 1)
            v = M[iu]
            ok = np.isfinite(v)
            real = v[ok][(lab[iu[0]] == lab[iu[1]])[ok]].mean() - v[ok][(lab[iu[0]] != lab[iu[1]])[ok]].mean()
            sh = []
            for _ in range(1000):
                L = rng.permutation(lab)
                q = (L[iu[0]] == L[iu[1]])[ok]
                sh.append(v[ok][q].mean() - v[ok][~q].mean())
            print(f"  {nm} · {wn} 구간: 안 {i:+.2f} / 밖 {o:+.2f}, 차이 {real:+.2f} (무작위 최대 {max(sh):+.2f}, p {np.mean(np.array(sh) >= real):.3f})")
    _, _, C, _ = stat(x, g, TEST)
    print("  뒤 구간 묶음별 안 상관:", {k: round(np.nanmean(C.reindex(index=v, columns=v).values[np.triu_indices(len(v), 1)]), 2) for k, v in g.items() if len(v) > 1})
    R = pd.DataFrame({k: x[v].mean(axis=1) for k, v in g.items()})
    D = drivers(m)
    print("\n### T2 원인과의 관계 (여러 원인 함께 넣은 회귀, 원인 1표준편차당 월 %p, 괄호 t)")
    rows = []
    for k in g:
        r = {"시나리오": k}
        a, b = reg(R[k].loc[TRAIN[0]:TRAIN[1]], D), reg(R[k].loc[TEST[0]:TEST[1]], D)
        for v in D.columns:
            r[v] = " / ".join("-" if z is None else f"{z.at[v, 'b']:+.1f}({z.at[v, 't']:+.1f})" for z in (a, b))
        chk = []
        for v, sg in DRIVER.get(k, []):
            ok = b is not None and np.sign(b.at[v, "b"]) == sg and abs(b.at[v, "t"]) > 2 and (a is None or np.sign(a.at[v, "b"]) == sg)
            chk.append(f"{v}{'+' if sg > 0 else '-'}{'●' if ok else '✕'}")
        r["예상"] = " ".join(chk)
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n### T3 판정 안정성")
    s, a = score(x, g)
    s = s.loc["1995-01":"2026-11"]
    top = s.idxmax(axis=1)
    ch = (top != top.shift()).cumsum()
    dur = ch.value_counts()
    n3 = x.rolling(3, min_periods=3).sum().rank(axis=1, pct=True)
    nxt = pd.DataFrame({k: n3[v].mean(axis=1) for k, v in g.items()}).shift(-3).loc[s.index]
    nr = nxt.rank(axis=1, pct=True)
    st = pd.Series([nr.at[t, top[t]] for t in s.index[:-3]], index=s.index[:-3])
    K = s.notna().sum(axis=1).median()
    print(f"  1등 유지 기간 중앙값 {dur.median():.0f}개월, 평균 {dur.mean():.1f} | 다음 3개월(겹치지 않음) 상위 절반 {np.mean(st > 0.5) * 100:.0f}% (우연 {np.floor(K / 2) / K * 100:.0f}%), 또 1등 {np.mean(st == 1) * 100:.0f}% (우연 {100 / K:.0f}%)")
    print("\n### T5 다음 수익 (시장 대비 %, 시나리오 평균과의 차이. t 는 겹침 보정)")
    rows = []
    fr = {h: R.rolling(h).sum().shift(-h) for h in (1, 3, 6)}
    lead6 = R.rolling(6).sum().rank(axis=1)
    gr = s.rank(axis=1, ascending=False)
    up = s - s.shift(3)
    sel = {"1등": gr == 1, "1~2등": gr <= 2, "순위 가장 많이 오른 것": up.rank(axis=1, ascending=False) == 1, "꼴찌": gr == s.notna().sum(axis=1).max(),
           "1등이고 6개월도 1등(늦음)": (gr == 1) & (lead6.rank(axis=1, ascending=False).reindex(s.index) == 1),
           "1등인데 6개월은 1등 아님(새로 옴)": (gr == 1) & (lead6.rank(axis=1, ascending=False).reindex(s.index) != 1)}
    for nm, q in sel.items():
        r = {"고른 것": nm, "월": int(q.any(axis=1).sum())}
        for h in fr:
            f = fr[h].reindex(s.index)
            y = f.where(q).mean(axis=1) - f.mean(axis=1)
            y2 = y.loc[TEST[0]:]
            r[f"{h}개월"] = f"{y.mean() * 100:+.2f} (t {nw_t(y, h):+.1f})"
            r[f"{h}개월 2011~"] = f"{y2.mean() * 100:+.2f} (t {nw_t(y2, h):+.1f})"
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n지금 순위 (최근 월말 3개월 기준)")
    last = s.iloc[-1].sort_values(ascending=False)
    print({k: f"{v:.2f} (업종 {a.iloc[-1][k] * 100:.0f}% 상위)" for k, v in last.items()})
    # T6
    f = pd.read_pickle(bt3.OUT / f"priority_{m}.pkl")
    inv = {i: k for k, v in g.items() for i in v}
    t = f[f["rule"]].copy()
    t["sc"] = t["secname"].map(inv)
    t["R"] = t["R_E5"].clip(-1.5, 10)
    t["mo"] = t["sig_date"].dt.to_period("M")
    print(f"\n### T6 레이더 거래 {len(t)}건 중 시나리오 배정 {t['sc'].notna().mean() * 100:.0f}%")
    sm, df, si = [], [], []
    z = (t["R"] - t["R"].mean()) / t["R"].std()
    for _, q in t.assign(z=z).dropna(subset=["sc"]).groupby("mo"):
        v = q[["z", "sc", "secname"]].values
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                (si if v[i][2] == v[j][2] else sm if v[i][1] == v[j][1] else df).append(v[i][0] * v[j][0])
    for nm, q in (("같은 업종", si), ("같은 시나리오(다른 업종)", sm), ("다른 시나리오", df)):
        print(f"  {nm}: 쌍 {len(q)}, 결과 상관 {np.mean(q):+.2f} ± {np.std(q) / np.sqrt(max(len(q), 1)):.2f}")
    # 1등 시나리오에 속한 거래가 나았나
    pt = top.shift(1)
    t["istop"] = [inv.get(se) == pt.get(mo) for se, mo in zip(t["secname"], t["mo"])]
    q = t.dropna(subset=["sc"])
    print("  전달 1등 시나리오에 속한 거래:", q.groupby("istop")["R"].agg(["count", "mean", "sem"]).round(2).to_dict("index"))
    return g


if __name__ == "__main__":
    for m in [a for a in sys.argv[1:] if a in ("US", "KR")] or ["US", "KR"]:
        main(m)
