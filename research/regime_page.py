"""regime_view.json + regime_view.html -> results/국면별_규칙과_지수비교.html (먼저 python research/regime_view.py)"""
import json,re
j=json.load(open('results/backtest/regime_view.json',encoding='utf-8'))
j['neg']={k:sum(v<0 for v in j['years'][k].values()) for k in('live','hold')}
print(j['neg'], j['curve']['live'][-1], j['curve']['hold'][-1], min(j['curve']['hold']))
d={k:j[k] for k in('acct','neg','curve','steps','joint','eps','years')}
d['cells']={k:{s:{x:v[s][x] for x in('share','t','live','hold')} for s in('상승장','조정','하락장')} for k,v in j['cells'].items()}
sc=json.load(open('results/backtest/stage_check.json',encoding='utf-8'))['index']
d['adj']=[[('미국','코스피','코스닥')[i] if n==0 else '',p.replace('~',' ~ ').strip(),*[x['strat'][z]['sharpe'] for z in('200일선만','조정 절반','상승장만')]] for i,k in enumerate(('US','KS','KQ')) for n,(p,x) in enumerate(sc[k]['periods'].items())]
print(d['adj'])
bad=[(k,s,p) for k,v in j['cells'].items() for s in('상승장','조정','하락장') for p in('05~14','15~26') if v[s][p]['live']<=v[s][p]['hold']]
print('두 기간 중 진 칸',bad)
h=open('research/regime_view.html',encoding='utf-8').read(); assert h.count('/*DATA*/null')==1
h=h.replace('/*DATA*/null',json.dumps(d,ensure_ascii=False,separators=(',',':')))
open('results/국면별_규칙과_지수비교.html','w',encoding='utf-8').write(h)
