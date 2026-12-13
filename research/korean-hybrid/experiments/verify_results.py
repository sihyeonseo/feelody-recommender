"""Run from the unpacked directory. Recomputes overlap from IDs and replays human-grade decisions."""
import csv,json,sys,statistics
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((p/name).open(encoding='utf-8-sig')))
def table(path,rows):
 with (p/path).open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator=chr(10))
    w.writeheader();w.writerows(rows)
records=[]
for f in sorted([*p.glob('syn_*.json'),*p.glob('shift_*.json')]):
 d=json.loads(f.read_text())
 mode=f.name.split('_')[0]
 exact=json.loads((p/f"{mode}_{d['n']}_Flat_0.json").read_text())['ids']
 hits=[len(set(a)&set(b)) for a,b in zip(exact,d['ids'])]
 assert hits==d['hits'] and len(hits)==len(exact)==len(d['ms'])
 assert np.isclose(np.mean(hits)/30,d['recall'])
 for start in range(0,len(hits),128):
    s=slice(start,start+128)
    h=hits[s];ms=d['ms'][s]
    records.append(dict(run=mode,sigma=.32 if start else .08,n=d['n'],method=d['kind'],param=d['setting'],nlist=d['lists'],overlap=sum(h),slots=len(h)*30,recall=sum(h)/(len(h)*30),all30=h.count(30),median_ms=np.median(ms),p95_ms=np.percentile(ms,95),build_s=d['build'],index_mib=d['mib']))
if records:
 assert len(records)==35
 table('scale_summary.csv',records)
else:
 records=read('scale_summary.csv')
 assert len(records)==35
 for row in records: assert np.isclose(float(row['recall']),int(row['overlap'])/int(row['slots']))
 print('Synthetic summary checked. Run scale.py and shift.py for raw ID comparison.')
t=read('t4.csv')[1:]
assert len(t)==113
x=np.array([[float(v[k])*1000 for k in ('query_s','search_s','rerank_s')] for v in t])
print('T4 median and p95 ms',np.percentile(np.column_stack([x,x.sum(axis=1)]),[50,95],axis=0))
print('T4 rerank share',x[:,2].sum()/x.sum())
assert round(100*x[:,2].sum()/x.sum(),2)==97.17
a={r['diary']:r for r in read('A3.csv')}
pairs=read('pairs.csv')
assert len(a)==len(pairs)==len(set(r['diary'] for r in pairs))==102
miss=[];unknown=[];checked=0;err=[]
for r in pairs:
 z=a[r['diary']]
 b,e,h=[int(z[k]) for k in ['BM25','E5_KURE','Hybrid']]
 err.append(abs(float(r['cpu_base'])-float(r['old_base_logit'])))
 if (b if int(r['cpu_bm_wins']) and not int(r['same']) else e)==h: checked+=1
 if h<2:
    if b>=2:miss.append(r)
    else:unknown.append(r)
assert len(miss)==6 and len(unknown)==40
print('Agreement on grade',checked,'max abs logit delta',max(err),'ref missing among 40',sum(r['ref_in_pool']=='0' for r in unknown))
for m in miss:print(m['diary'],m['bm_e5_rank'],round(float(m['cpu_base'])-float(m['cpu_bm']),4))
sweep=[]
for boost in [0,.25,.5,1,2,3,4,6,8,100]:
 y=[]
 for r in pairs:
    z=a[r['diary']]
    bm=not int(r['same']) and float(r['cpu_bm'])+boost>float(r['cpu_base'])
    score=int(z['BM25' if bm else 'E5_KURE'])
    y.append((score>=2,int(z['Hybrid'])>=2))
 sweep.append(dict(bonus=boost,hit=sum(i for i,j in y),wins=sum(i and not j for i,j in y),losses=sum(j and not i for i,j in y)))
print(sweep)
table('rerank_sensitivity.csv',sweep)
# All positive switching thresholds, tie goes to original winner.
margins=sorted({float(r['cpu_base'])-float(r['cpu_bm']) for r in pairs if not int(r['same']) and float(r['cpu_base'])>=float(r['cpu_bm'])})
curve=[]
for m in [None]+margins:
    decisions=[]
    for r in pairs:
        gap=float(r['cpu_base'])-float(r['cpu_bm'])
        bm=not int(r['same']) and (gap<0 if m is None else gap<=m)
        z=a[r['diary']]
        decisions.append((int(z['BM25' if bm else 'E5_KURE'])>=2,int(z['Hybrid'])>=2))
    curve.append(dict(just_above=m,hits=sum(x for x,y in decisions),wins=sum(x and not y for x,y in decisions),losses=sum(y and not x for x,y in decisions)))
table('all_thresholds.csv',curve)
print('states',len(curve),'best',max(curve,key=lambda x:x['hits']),'first all gains',next(c for c in curve if c['wins']==6))
