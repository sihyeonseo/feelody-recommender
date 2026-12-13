"""Recompute BM25 winner and the original E5-KURE winner on a common CPU model."""
from pathlib import Path
import sys,zipfile,json,csv,io,hashlib,os
os.environ.update(OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'serving'))
from engine import Search
a1,diary,kit,weights=map(Path,sys.argv[1:])
os.environ.update(FEEL_KIT=str(kit.resolve()),FEEL_MODELS=str(weights.resolve()),FEEL_DEVICE='cpu')
z=zipfile.ZipFile(a1)
cfg=json.loads(z.read('config.json'))
for f,k in [(diary,'csv_sha'),(kit,'zip_sha')]:assert hashlib.sha256(f.read_bytes()).hexdigest()==cfg[k]
model=Search('hybrid')
groups={g['lyric_group_id']:g for g in model.groups}
texts={r['diary_id']:r['text'] for r in csv.DictReader(diary.open(encoding='utf-8-sig'))}
rank=list(csv.DictReader(io.StringIO(z.read('rankings.csv').decode('utf-8-sig'))))
with (base/'pairs.csv').open('w') as out:
 w=csv.writer(out)
 w.writerow(['diary','bm_e5_rank','bm_kure_rank_orig','same','ref_in_pool','ref_is_base','ref_is_bm','old_base_logit','cpu_base','cpu_bm','cpu_bm_wins'])
 for row in csv.DictReader((base/'A3.csv').open()):
    d=row['diary']
    rr=[i for i in rank if i['diary']==d]
    a,=[i for i in rr if float(i['kure_rank'] or 0)==1]
    b,=[i for i in rr if int(i['bm25_rank'])==1]
    ref,=[i for i in rr if i['is_reference']=='True']
    assert model.groups[model.bm.first(texts[d])]['lyric_group_id']==b['group']
    same=a['group']==b['group']
    if same:assert row['BM25']==row['E5_KURE']
    args=[groups[i['group']] for i in (a,b)]
    sa,sb=model.score(texts[d],args)
    win=(sb>sa or (sb==sa and b['group']<a['group']))
    w.writerow([d,b['e5_rank'],b['kure_rank'],int(same),int(int(ref['e5_rank'])<=30 or ref==b),int(ref==a),int(ref==b),a['kure_logit'],sa,sb,int(win)])
    out.flush()
