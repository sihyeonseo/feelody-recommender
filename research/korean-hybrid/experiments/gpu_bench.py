"""Optional GPU ablation on the six synthetic UI inputs. No diary or lyrics in output."""
import os,ast,json,time,random,statistics,hashlib
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
import numpy as np,torch,transformers
from engine import Search,rank
configs=[('fp32_b4',4,512,False,False),('amp_b4',4,512,False,True),('amp_b8',8,512,False,True),('amp_b8_sort',8,512,True,True),('amp_b8_sort384',8,384,True,True)]
def measure(model,text,docs,c):
    name,b,max_len,sort,amp=c
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter_ns()
    t=model.tok([text]*len(docs),[x['lyrics_text'] for x in docs],truncation=True,max_length=max_len,return_token_type_ids=False,padding=False)
    order=list(range(len(docs)))
    if sort:order.sort(key=lambda i:-len(t['input_ids'][i]))
    logits=np.full(len(docs),np.nan)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16,enabled=amp):
        for j in range(0,len(order),b):
            ix=order[j:j+b]
            tokens=model.tok.pad([{k:v[i] for k,v in t.items()} for i in ix],padding=True,return_tensors='pt').to('cuda')
            logits[ix]=model.rr(**tokens).logits.float().reshape(-1).cpu().numpy()
    torch.cuda.synchronize()
    ms=(time.perf_counter_ns()-start)/1e6
    return dict(ms=ms,peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20,top3=rank(logits,docs,3))
def main():
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    os.environ['FEEL_DEVICE']='cuda'
    m=Search('hybrid')
    texts=ast.literal_eval(Path('static/app.js').read_text().split('const examples=')[1].split(';')[0])
    assert len(texts)==6
    cases=[]
    for text in texts:
        q,_=m.enc.encode([text],'query: ')
        pool=rank(m.matrix@q[0],m.groups,30)
        extra=m.bm.first(text)
        if extra is not None and extra not in pool:pool.append(extra)
        cases.append((text,[m.groups[i] for i in pool]))
    for c in configs:measure(m,*cases[0],c)
    rng=random.Random(2711)
    results=[]
    for rep in range(3):
        for i,case in enumerate(cases):
            order=configs.copy()
            rng.shuffle(order)
            runs={}
            for c in order:
                try:runs[c[0]]=measure(m,*case,c)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    runs[c[0]]={'oom':True}
            if 'oom' in runs['fp32_b4']:raise RuntimeError('Baseline OOM')
            results.append(dict(rep=rep,example=i,pool=len(case[1]),runs=runs))
            print('progress',len(results),'/ 18',flush=True)
    summary={}
    for name,*_ in configs:
        ok=[x for x in results if 'ms' in x['runs'][name]]
        if not ok:summary[name]={'oom':len(results)};continue
        def top(x,k):return x['runs'][k]['top3']
        mismatched={x['example'] for x in ok if top(x,name)[0]!=top(x,'fp32_b4')[0]}
        summary[name]=dict(n=len(ok),oom=len(results)-len(ok),median_ms=statistics.median(x['runs'][name]['ms'] for x in ok),
           peak_alloc_mib=max(x['runs'][name]['peak_alloc_mib'] for x in ok),
           examples_with_changed_top1=sorted(mismatched),
           same_top3_set=sum(set(top(x,name))==set(top(x,'fp32_b4')) for x in ok))
    print(json.dumps(summary,indent=2))
    Path('gpu_pilot.json').write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),transformers=transformers.__version__,configs=configs,summary=summary,rows=results),indent=2))
if __name__=='__main__':main()
