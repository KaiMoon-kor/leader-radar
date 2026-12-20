"""돈의 흐름 조건을 현재 지수 배분 규칙(고물가 → 단기국채 포함)에 더해 보기. 원화, 2005~. python flow_index.py

기준 = macro_index V1 (2026-12-20 적용된 규칙). 각 변형: 국면이면 그 칸 지수 부분을 미 단기국채로(V1 과 같은 방식) / 절반.
신호는 장 마감 뒤 값 -> 하루 늦춰 (flow_study.daily) + 매매 하루 더 늦게.
"""
import numpy as np
import pandas as pd

import flow_study as FS
import macro_index as MI

F, D = MI.F, MI.D
pd.set_option("display.width", 260)


def run(m):
    cal, risk, r2, sh, tb, w, L, infl = MI.build(m)
    f = FS.daily("US" if m == "US" else "KR").reindex(cal).shift(1)
    st = FS.flow_states(f)
    port = lambda w_, sh_: F.port(cal, risk, r2, sh_, w_, L)   # noqa: E731
    base_w = np.where(infl, 0, w)
    base_sh = pd.Series(np.where(infl, tb, sh), index=cal)
    out = {"현재 규칙 (고물가 포함)": port(base_w, base_sh)}
    y = FS.FD.yahoo()
    l1 = lambda s: s.reindex(cal.union(s.index)).ffill().reindex(cal).shift(2)   # noqa: E731
    es = l1(y["EEM"]) / l1(y["SPY"])
    extra = {}
    for wd in (63, 126, 252):
        for th in (-0.05, -0.10, -0.15):
            x = es / es.shift(wd) - 1
            extra[f"신흥국 약세 {wd}일 {th:+.0%}"] = (x < th).fillna(False).values
    names = [k for k in ("신흥국 약세", "신용 위험회피", "외국인 이탈", "대형주 쏠림", "시장 폭 약함", "순유동성 감소") if k in st]
    conds = {k: (st[k] == 1).fillna(False).values for k in names}
    conds.update(extra if m == "KR" else {})
    for k, c in conds.items():
        out[f"{k} → 단기국채"] = port(np.where(c, 0, base_w), pd.Series(np.where(c, tb, base_sh), index=cal))
        out[f"{k} → 절반"] = port(np.where(c, base_w * 0.5, base_w), pd.Series(np.where(c, tb, base_sh), index=cal))
    rows = []
    for nm, r in out.items():
        x = {"규칙": nm}
        sh_ = []
        for pn, lo, hi in D.BP.PERIODS:
            e = (1 + r.loc[lo:hi]).cumprod()
            mm = D.BP.metrics(e / e.iloc[0])
            x[pn] = f"{mm['CAGR'] * 100:.1f}% ({mm['MDD'] * 100:.0f}%) {mm['샤프']}"
            sh_.append(float(mm["샤프"]))
        x["샤프 모두↑"] = ""
        rows.append((x, sh_))
    b = rows[0][1]
    for x, s in rows[1:]:
        x["샤프 모두↑"] = "●" if all(a > c for a, c in zip(s[:3], b[:3])) else ""
    nm = "미국 칸" if m == "US" else "코스피 칸"
    print(f"\n### {nm} (원화)  칸 = 연수익 (MDD) 샤프")
    print(pd.DataFrame([x for x, _ in rows]).to_string(index=False))


if __name__ == "__main__":
    for m in ("US", "KR"):
        run(m)
