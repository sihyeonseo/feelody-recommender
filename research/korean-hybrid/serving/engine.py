"""One isolated model process. Never download models on the inference path."""
from pathlib import Path
import os, hashlib, zipfile, io, json, time

BASE = Path(__file__).resolve().parent
E5 = "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3"
RR = "ad02a90a6bb00811bc9bfe9fdf2f0fdb7f89ad64"
KIT = "7261f600851c856adc14ce0f8485d064d59dbeddc9e69f3ba2a368f2d818e893"

def check_file(path, digest):
    with path.open("rb") as src:
        if hashlib.file_digest(src,"sha256").hexdigest() != digest:
            raise ValueError("artifact integrity")

def verify(root):
    for line in (BASE/"checksums.txt").read_text().splitlines():
        digest, name = line.split()
        check_file(root/name,digest)

def rank(scores, groups, n):
    import numpy as np
    if len(scores)!=len(groups) or not np.isfinite(scores).all():
        raise ValueError("invalid scores")
    return sorted(range(len(groups)),key=lambda i:(-float(scores[i]),groups[i]["lyric_group_id"]))[:n]

class Search:
    def __init__(self, mode):
        import numpy as np
        from lexical import BM25
        self.mode=mode
        kit=Path(os.getenv('FEEL_KIT',BASE/'private/feelody_live_model_kit.zip'))
        check_file(kit,KIT)
        with zipfile.ZipFile(kit) as z:
            prefix='feelody-live/artifacts/'
            data=z.read(prefix+'b1_e5_v01/groups.json')
            cache=prefix+'modern_large_dev01/'
            manifest=json.loads(z.read(cache+'manifest.json'))
            if manifest['groups_sha256']!=hashlib.sha256(data).hexdigest() or manifest['revision']!=E5:
                raise ValueError("manifest")
            self.groups=json.loads(data)
            if len({g["lyric_group_id"] for g in self.groups})!=2242 or len(self.groups)!=2242:
                raise ValueError("groups")
            if mode=='hybrid':
                self.matrix=np.concatenate([np.load(io.BytesIO(z.read(cache+f'groups_{i:05d}.npy')),allow_pickle=False)
                    for i in range(0,len(self.groups),manifest['block'])])
                if self.matrix.shape!=(2242,1024) or not np.allclose(np.linalg.norm(self.matrix,axis=1),1):
                    raise ValueError("matrix")
        self.bm=BM25(self.groups)
        self.device='cpu'
        if mode=='hybrid':
            import torch
            from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
            from encoder import Encoder
            root=Path(os.getenv('FEEL_MODELS',BASE/'modelcache'))
            verify(root)
            torch.set_num_threads(int(os.getenv('FEEL_THREADS','4')))
            torch.set_num_interop_threads(1)
            self.device=os.getenv('FEEL_DEVICE','cpu')
            if self.device not in ('cpu','cuda') or (self.device=='cuda' and not torch.cuda.is_available()):
                raise RuntimeError('device')
            self.enc=Encoder(str(root/'e5'),local=True,device=self.device)
            self.tok=AutoTokenizer.from_pretrained(root/'rr',local_files_only=True)
            cfg=AutoConfig.from_pretrained(root/'rr',local_files_only=True)
            cfg.reference_compile=False
            self.rr=AutoModelForSequenceClassification.from_pretrained(root/'rr',config=cfg,
               local_files_only=True,use_safetensors=True,attn_implementation='eager').to(self.device).eval()
            # Smoke a single real pair before exposing readiness, not a full latency trial.
            self.enc.encode(['준비 확인'],'query: ')
            self.score('준비 확인',self.groups[:1])

    def score(self, text, groups):
        import torch
        scores=[]
        with torch.inference_mode():
            for j in range(0,len(groups),4):
                batch=groups[j:j+4]
                toks=self.tok([text]*len(batch),[g['lyrics_text'] for g in batch],max_length=512,
                              padding=True,truncation=True,return_token_type_ids=False,return_tensors='pt')
                scores.extend(self.rr(**toks.to(self.device)).logits.reshape(-1).tolist())
        return scores

    def search(self, text, report):
        stages={}
        def mark(stage):
            report(stage)
            return time.perf_counter()
        def done(name,start):
            stages[name]=round(1000*(time.perf_counter()-start),2)
        pool=[]
        if self.mode=='hybrid':
            t=mark("encode")
            vector,_=self.enc.encode([text],"query: ")
            done("encode",t)
            t=mark("dense")
            pool=rank(self.matrix@vector[0],self.groups,30)
            done("dense",t)
        t=mark("lexical")
        extra=self.bm.first(text)
        added=extra is not None and extra not in pool
        if added: pool.append(extra)
        done("lexical",t)
        if not pool: return {"song":None,"pool":0,"stages_ms":stages}
        groups=[self.groups[i] for i in pool]
        winner=0
        if self.mode=="hybrid":
            t=mark("rerank")
            winner=rank(self.score(text,groups),groups,1)[0]
            done("rerank",t)
        s=groups[winner]["songs"][0]
        return dict(song={k:str(s[k]) for k in ("song_id","title","artist")},pool=len(pool),
                    added=added,source="BM25" if pool[winner]==extra and added else
                    ("E5 + BM25" if pool[winner]==extra else "E5"),stages_ms=stages)

def worker(conn, mode, substitute=None):
    try:
        impl=(substitute or Search)(mode)
        conn.send(("ready",dict(device=impl.device,groups=len(impl.groups))))
        while True:
            text=conn.recv()
            if text is None: break
            try:
                result=impl.search(text,lambda s:conn.send(("stage",s)))
                conn.send(("done",result))
            except Exception:
                conn.send(("failed","inference"))
                break
            finally:
                del text
    except Exception as exc:
        try: conn.send(("fatal",type(exc).__name__))
        except (EOFError,BrokenPipeError,OSError): pass
    finally:
        conn.close()
