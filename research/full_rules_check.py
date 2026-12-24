"""full_rules.py 가 실제 운영 코드(playbook.sleeve_targets)와 같은 비중을 내는지 날짜별 대조 + 남은 단서 재확인."""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import full_rules as FR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import playbook as PB

OLD = "v6" in sys.argv[1:]                               # 2026-12-24 변경 전 규칙
S = FR.rules(OLD)
PB.US_ODD_2X = OLD or PB.US_ODD_2X
D, K = FR.D, FR.K
spy, kospi, kq = D.BP.index_tr("US").dropna(), FR.B3.indices()["KOSPI"]["Close"].astype(float), K.kq
vix = D.px[["^VIX", "^VIX3M"]]
th = FR.MX.F.D4.thrust_series(spy.loc["2005-06-01":].index).fillna(False).astype(bool)
rng = np.random.default_rng(1)
bad, n = {k: [] for k in S}, {k: 0 for k in S}
days = S["US"].index[260:-2]
pick = sorted(set(rng.choice(len(days), 350, replace=False)))
for i in pick:
    d = days[i]                                             # 판정일
    a, b, c = spy.loc[:d], kospi.loc[:d], kq.loc[:d]
    t = PB.sleeve_targets(a, b, c, vix.loc[:d], thrust=th.loc[:d])
    for k, s in (("US", a), ("KS", b), ("KQ", c)):
        nx = S[k].index[S[k].index > s.index[-1]]
        if not len(nx):
            continue
        r = S[k].loc[nx[0]]                                   # 다음 거래일에 적용되는 값
        if r["hot"]:
            continue
        n[k] += 1
        if abs(r["w"] - t[k]["w"]) > .01 or (t[k]["w"] > 0 and r["L"] != t[k]["L"]):
            bad[k].append((str(s.index[-1].date()), round(float(r["w"]), 2), round(t[k]["w"], 2), r["L"], t[k]["L"]))
print("비교한 날", n, "다른 날", {k: len(v) for k, v in bad.items()})
print({k: v[:8] for k, v in bad.items()})
if OLD:
    sys.exit()
hot = S["US"]["hot"]
print("고물가 구간(월):", sorted({str(x) for x in hot[hot].index.to_period("M")}))
B = {k: FR.sleeve(S, k) for k in S}
base = FR.account(B)
# 1월 첫 거래일 재조정 확인: 세 칸이 같은 금액이 되는 날
print("재조정 있는 계좌와 없는 계좌:", FR.f3(base), "/ 재조정 없음:", FR.f3(((1 + pd.DataFrame(B).loc["2005-06-01":].fillna(0)).cumprod().mean(axis=1)).pct_change().fillna(0)))
# 단서: 코스피 칸 시나리오 D·주도주 를 월말+10일에
import pre_leader as PL
import scenario_buy as SB
code = FR.B3.kr_meta()
code = set(code.index[code["market"] == "KOSPI"])
op = PL.port
PL.port = lambda D_, s, m, *a, **k: op(D_, s, m & pd.Series(m.columns.isin(code), index=m.columns), *a, **k)
for off in (0, 10):
    with contextlib.redirect_stdout(io.StringIO()):
        o = SB.run("KR", off)[1]
    r = FR.account({**B, "KS": FR.sleeve(S, "KS", o[("D", "주도주")])})
    print(f"시나리오 D·주도주 월말+{off}일:", FR.f3(r), FR.verdict(r, base))
