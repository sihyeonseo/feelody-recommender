"""Synthetic stress test only. No user data required. Run with Python 3.12."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='6',MKL_NUM_THREADS='1')
import numpy as np,faiss,time,json,gc,tempfile,platform
from pathlib import Path
d=128
ip=faiss.METRIC_INNER_PRODUCT
rng=np.random.default_rng(2711)
centers=rng.standard_normal((512,d),dtype='f')
faiss.normalize_L2(centers)
def block(n):
    v=rng.standard_normal((n,d),dtype='f')
    v*=.08
    v+=centers[rng.integers(len(centers),size=n)]
    faiss.normalize_L2(v)
    return v
noise=rng.standard_normal((128,d),dtype='f')
base=centers[rng.integers(len(centers),size=128)]
q=np.vstack([base+a*noise for a in [.08,.32]])
faiss.normalize_L2(q)
x=np.empty((1000000,d),'f')
for j in range(0,len(x),10000):x[j:j+10000]=block(10000)
print('generated',flush=True)
for n,L in [(1000000,1024)]:
    v=x[:n]
    for kind in ['Flat','IVF']:
        faiss.omp_set_num_threads(6)
        t=time.perf_counter()
        if kind=='Flat':idx=faiss.IndexFlatIP(d)
        elif kind=='HNSW':
            idx=faiss.IndexHNSWFlat(d,12,ip)
            idx.hnsw.efConstruction=36
        else:
            coarse=faiss.IndexFlatIP(d)
            if kind=='IVF':idx=faiss.IndexIVFFlat(coarse,d,L,ip)
            else:
                idx=faiss.IndexIVFPQ(coarse,d,L,16,8,ip)
                idx.pq.cp.niter=8
            idx.cp.niter=8
            idx.train(v[:min(n,max(12000,L*40))])
        idx.add(v)
        build=time.perf_counter()-t
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'index.bin'
            faiss.write_index(idx,str(p))
            mib=p.stat().st_size/2**20
        faiss.omp_set_num_threads(1)
        for setting in ([0] if kind=='Flat' else [32,128] if kind=='HNSW' else [4,16,64]):
            if kind=='HNSW':idx.hnsw.efSearch=setting
            elif kind!='Flat':idx.nprobe=setting
            for i in range(4):idx.search(q[i:i+1],30)
            result=[]; ms=[]
            for i in range(len(q)):
                t=time.perf_counter_ns()
                ids=idx.search(q[i:i+1],30)[1][0]
                ms.append((time.perf_counter_ns()-t)/1e6)
                result.append(ids)
            result=np.array(result)
            if kind=='Flat':truth=result.copy()
            hits=[len(set(a)&set(b)) for a,b in zip(truth,result)]
            rec=dict(n=n,kind=kind,setting=setting,lists=L if kind.startswith('IVF') else None,recall=sum(hits)/(30*len(q)),median=float(np.median(ms)),p95=float(np.percentile(ms,95)),build=build,mib=mib)
            print(rec,'recall halves',np.mean(hits[:128])/30,np.mean(hits[128:])/30,flush=True)
            Path(f'shift_{n}_{kind}_{setting}.json').write_text(json.dumps(dict(**rec,hits=hits,ms=ms,ids=result.tolist(),faiss=faiss.__version__,numpy=np.__version__,python=platform.python_version())))
        del idx
        gc.collect()
