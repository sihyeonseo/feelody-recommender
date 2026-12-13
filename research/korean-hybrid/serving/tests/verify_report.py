"""Recalculate the published CPU measurements from the saved JSON. No model needed."""
from pathlib import Path
from statistics import median
import json, sys
report=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'reports/burst_hybrid.json'
r=json.loads(report.read_text(encoding='utf-8'))
snap=r['first_snapshot']
ok=r['statuses']['202']
busy=r['statuses'].get('503',0)
assert ok+busy==r['requests']==len(r['post_ms'])
assert snap['active']<=1 and snap['waiting']<=snap['max_waiting']
assert len(r['retry_headers'])==busy and all(int(x)>0 for x in r['retry_headers'])
fast=r['opt_in_sequential_bm25_http_ms']
assert len(fast)==busy==r['final']['counts'].get('quick_done',0)
completed=r['completed']
assert len(completed)==ok and all(i['state']=='done' for i in completed)
assert r['after_drain']['state']=='done' and r['final']['counts']['done']==ok+1
assert r['final']['active']==r['final']['waiting']==0 and r['live_probes']>0
share=sum(i['stages_ms']['rerank'] for i in completed)/sum(i['run_ms'] for i in completed)
print('device',snap['device'],'admitted',ok,'busy',busy,'drain_s',r['drain_s'],'live_checks',r['live_probes'])
print('rerank_share',f'{share:.2%}','sequential_quick_median_ms',median(fast) if fast else 'N/A')
