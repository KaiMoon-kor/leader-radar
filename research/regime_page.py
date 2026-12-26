"""regime_view.json + regime_view.html -> results/국면별_규칙과_지수비교.html (단독 페이지) 와 site/regime.html (포트폴리오 탭에서 펼치는 화면)
규칙이 바뀌면: python research/regime_view.py ; python research/regime_page.py ; site/regime.html 커밋 ; site.yml 실행"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

ST = ("상승장", "조정", "하락장")
j = json.load(open("results/backtest/regime_view.json", encoding="utf-8"))
sc = json.load(open("results/backtest/stage_check.json", encoding="utf-8"))["index"]
d = {k: j[k] for k in ("acct", "curve", "steps", "joint", "eps", "years")}
d["neg"] = {k: sum(v < 0 for v in j["years"][k].values()) for k in ("live", "hold")}
d["cells"] = {k: {s: {x: v[s][x] for x in ("share", "t", "live", "hold")} for s in ST} for k, v in j["cells"].items()}
d["adj"] = [[nm if n == 0 else "", p.replace("~", " ~ ").strip(), *[x["strat"][z]["sharpe"] for z in ("200일선만", "조정 절반", "상승장만")]]
            for k, nm in (("US", "미국"), ("KS", "코스피"), ("KQ", "코스닥")) for n, (p, x) in enumerate(sc[k]["periods"].items())]
d["ver"] = C.RULE_VERSION.split()[0]
bad = [(k, s, p) for k, v in j["cells"].items() for s in ST for p in ("05~14", "15~26") if v[s][p]["live"] <= v[s][p]["hold"]]
print("규칙", d["ver"], "| 두 기간 중 지수보다 못한 칸 (본문은 미국 상승장 05~14 하나라고 적음):", bad, "| 손실 난 해", d["neg"])
assert bad == [("US", "상승장", "05~14")], "본문 문장도 고칠 것"
h = open("research/regime_view.html", encoding="utf-8").read()
assert h.count("/*DATA*/null") == 1 and h.count("</head><body>") == 1 and f"v{d['ver'][1:]} 규칙" in h, "본문에 적힌 규칙 버전 확인"
put = lambda x, page: page.replace("/*DATA*/null", json.dumps(x, ensure_ascii=False, separators=(",", ":")))
# 단독 페이지: 2026-12-24 종가 상태를 고정으로 적어 둠
now = {"US": {"step": "평상시", "L": 1}, "KS": {"step": "공포 매수 2", "L": 1}, "KQ": {"step": "보유", "L": 1}}
open("results/국면별_규칙과_지수비교.html", "w", encoding="utf-8").write(put({**d, "now": now}, h))
# 사이트: 지금 상태는 부모 화면이 매일 자료로 넣어 준다. 높이는 내용에 맞춰 부모 iframe 에 알림
s = put(d, h).replace("</head><body>", '</head><body class="site">').replace("IBM+Plex+Sans+KR:wght@400;500;600&family=Noto+Serif+KR:wght@600", "Noto+Sans+KR:wght@400;500;700")
s = s.replace("</body></html>", "<script>FOLD;if(frameElement){document.documentElement.style.overflow='hidden';const fit=()=>{frameElement.style.height=Math.ceil(document.body.getBoundingClientRect().height)+2+'px'};const fr=new ResizeObserver(fit);fr.observe(document.body);document.addEventListener('toggle',fit,true);addEventListener('load',fit)}else{document.body.insertAdjacentHTML('afterbegin','<p style=\"padding:14px 14px 0\"><a href=\"./#alloc\" style=\"color:var(--teal)\">주도주 레이더로 돌아가기</a></p>')}</script>\n</body></html>")
# 폰에서 너무 길지 않게: 규칙 그림·국면별 비교·하락장 비교·조정장 시험은 제목을 눌러 연다 (요약과 주의점은 늘 보임)
fold = """for(const h of document.querySelectorAll('h2,h3'))if(['조정장에 지수를','시장마다 규칙','세 시장, 세','차이는 시장이'].some(t=>h.textContent.startsWith(t))){const d=document.createElement('details'),m=document.createElement('summary');d.className='fold';h.before(d);m.append(h);d.append(m);let n=d.nextSibling;while(n){const x=n.nextSibling;d.append(n);n=x}}"""
assert s.count("FOLD;") == 1
s = s.replace("FOLD;", fold + ";")
assert "frameElement" in s and "Noto+Sans+KR" in s
open("site/regime.html", "w", encoding="utf-8", newline="\n").write(s)
