"""Single-process admission controller plus one restartable model child."""
import asyncio, os, secrets, math, multiprocessing as mp, time
from dataclasses import dataclass
from collections import deque, Counter
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field
from engine import worker, BASE, Search

now=time.monotonic
def num(key, default, low=1, high=3600):
    v=int(os.getenv("FEEL_"+key,default))
    if not low<=v<=high: raise ValueError(key)
    return v

@dataclass
class Job:
    key:str
    text:str
    born:float
    state:str="queued"
    stage:str="queued"
    started:float=0
    ended:float=0
    result:dict|None=None

class Broker:
    def __init__(self, substitute=None):
        self.mode=os.getenv('FEEL_MODE','bm25')
        if self.mode not in ('bm25','hybrid'): raise ValueError('mode')
        self.substitute=substitute
        self.slots=num('QUEUE',2,0,16)
        self.wait=num('WAIT',240)
        self.limit=num('TIMEOUT',120)
        self.boot=num('BOOT',300)
        self.ttl=num('TTL',300)
        self.rate=num('RATE',30,1,10000)
        self.history=deque(maxlen=100)
        self.jobs={}
        self.q=deque()
        self.count=Counter()
        self.active=None
        self.status="starting"
        self.info={}
        self.events=deque()
        self.proc=self.pipe=None
        self.stopping=False
        self.faults=0
        self.last_error=None

    def finish(self,j,state,result=None):
        j.text=""
        j.state=j.stage=state
        j.ended=now()
        j.result=result
        self.count[state]+=1
        if state=='done':
            self.history.append(round((j.ended-j.started)*1000,2))
        if j is self.active:self.active=None

    def sweep(self):
        t=now()
        while self.q and t-self.q[0].born>=self.wait:
            self.finish(self.q.popleft(),'expired')
        while self.events and t-self.events[0]>=60:self.events.popleft()
        for key,j in list(self.jobs.items()):
            if j.ended and t-j.ended>=self.ttl: del self.jobs[key]

    def admit(self,text):
        self.sweep()
        def reject(state,code,delay):
            self.count[state]+=1
            raise HTTPException(code,state,headers={"Retry-After":str(delay)})
        if self.status!='ready' or self.stopping:reject('unavailable',503,5)
        if len(self.events)>=self.rate:reject('rate_limited',429,max(1,math.ceil(60-now()+self.events[0])))
        if len(self.q)+int(self.active is not None)>=1+self.slots:
            typical=self.history[-1]/1000 if self.history else (30 if self.mode=='hybrid' else 1)
            age=now()-self.active.started if self.active else 0
            reject('full',503,max(1,math.ceil(typical-age)))
        if len(self.jobs)>=512:reject('capacity',503,5)
        j=Job(secrets.token_urlsafe(24),text,now())
        self.jobs[j.key]=j
        self.q.append(j)
        self.events.append(j.born)
        self.count['accepted']+=1
        self.dispatch()
        return self.view(j)

    def view(self,j):
        t=j.ended or now()
        return {"job":j.key,"state":j.state,"stage":j.stage,"result":j.result,
                "position":list(self.q).index(j)+1 if j.state=="queued" else 0,
                "wait_ms":round(1000*((j.started or t)-j.born)),
                "run_ms":round(1000*(t-j.started)) if j.started else 0}

    def dispatch(self):
        if self.status!='ready' or self.active or not self.q or self.stopping:return
        j=self.q.popleft()
        self.active=j
        j.started=now()
        j.state=j.stage="running"
        try:self.pipe.send(j.text)
        except (BrokenPipeError,OSError,EOFError):self.drop("worker_exit")
        finally:j.text=""

    def snapshot(self):
        self.sweep()
        times=sorted(self.history)
        def pct(q):return times[math.ceil(q*len(times))-1] if times else None
        return dict(status=self.status,mode=self.mode,device=self.info.get("device"),groups=self.info.get("groups"),
            active=int(self.active is not None),waiting=len(self.q),max_waiting=self.slots,
            current_stage=self.active.stage if self.active else None,counts=dict(self.count),
            p50_ms=pct(.5),p95_ms=pct(.95),samples=len(times),last_error=self.last_error,
            wait_limit_s=self.wait,run_limit_s=self.limit,retention_s=self.ttl,rate_per_min=self.rate)

    def drop(self,reason):
        self.last_error=reason
        self.status='restarting'
        if self.active:self.finish(self.active,'timeout' if reason=='timeout' else 'failed')
        self.faults+=1

    def reap(self):
        if self.pipe:
            self.pipe.close()
            self.pipe=None
        if self.proc:
            if self.proc.is_alive(): self.proc.terminate()
            self.proc.join(3)
            if self.proc.is_alive(): self.proc.kill(); self.proc.join(3)
            if self.proc.is_alive():raise RuntimeError('child not stopped')
            self.proc.close()
            self.proc=None

    async def loop(self):
        ctx=mp.get_context('spawn')
        try:
            while not self.stopping:
                if self.status=='offline':
                    self.sweep()
                    await asyncio.sleep(.25)
                    continue
                if self.status=='restarting':
                    await asyncio.to_thread(self.reap)
                    if self.faults>=3:
                        self.status='offline'
                        while self.q:self.finish(self.q.popleft(),'failed')
                        continue
                    self.count['restarts']+=1
                    await asyncio.sleep(min(2**(self.faults-1),4))
                    self.status='starting'
                if self.proc is None:
                    self.pipe,child=ctx.Pipe()
                    self.proc=ctx.Process(target=worker,args=(child,self.mode,self.substitute),daemon=True)
                    self.proc.start()
                    child.close()
                    booted=now()
                self.sweep()
                try:
                    while self.pipe.poll():
                        tag,data=self.pipe.recv()
                        if tag=="ready":self.status="ready"; self.info=data
                        elif tag=="stage" and self.active:self.active.stage=data
                        elif tag=="done" and self.active:
                            self.finish(self.active,"done",data)
                            self.faults=0
                        elif tag=="fatal":self.drop('init_'+data);break
                        else:self.drop('inference');break
                    if self.status!='restarting':
                        if not self.proc.is_alive():self.drop('worker_exit')
                        elif self.status=='starting' and now()-booted>self.boot:self.drop('boot_timeout')
                        elif self.active and now()-self.active.started>self.limit:self.drop('timeout')
                except (OSError,EOFError,BrokenPipeError):self.drop('worker_exit')
                self.dispatch()
                await asyncio.sleep(.02)
        finally:
            self.status='stopped'
            if self.active:self.finish(self.active,'failed')
            while self.q:self.finish(self.q.popleft(),'cancelled')
            await asyncio.to_thread(self.reap)

class Query(BaseModel):
    model_config=ConfigDict(extra='forbid',str_strip_whitespace=True)
    diary:str=Field(min_length=1,max_length=2000)

class BodyLimit:
    def __init__(self,app):self.app=app
    async def __call__(self,scope,receive,send):
        if scope['type']=='http' and scope['method']=='POST':
            data=bytearray()
            while True:
                m=await receive()
                if m['type']=='http.disconnect':return
                data.extend(m.get('body',b''))
                if len(data)>16384:
                    await JSONResponse({'detail':'too_large'},413,headers={'Cache-Control':'no-store'})(scope,receive,send)
                    return
                if not m.get('more_body'):break
            async def replay():
                nonlocal data
                if data is None:return await receive()
                payload=bytes(data)
                data=None
                return {'type':'http.request','body':payload,'more_body':False}
            return await self.app(scope,replay,send)
        return await self.app(scope,receive,send)

def create_app(substitute=None):
    broker=Broker(substitute)
    # Keep a completely independent lexical index for explicitly requested fallback.
    quick=None
    quick_active=0
    quick_events=deque()
    quick_rate=num('QUICK_RATE',60,1,10000)
    @asynccontextmanager
    async def lifespan(app):
        nonlocal quick
        if broker.mode=="hybrid" and substitute is None:
            quick=await asyncio.to_thread(Search,"bm25")
        task=asyncio.create_task(broker.loop())
        app.state.runner=task
        try:yield
        finally:
            broker.stopping=True
            await task
    app=FastAPI(title='Feelody',version='1.0',lifespan=lifespan,docs_url=None,redoc_url=None)
    app.state.broker=broker
    app.add_middleware(BodyLimit)
    @app.middleware('http')
    async def headers(req,call_next):
        if req.method in ('POST','DELETE') and req.headers.get('origin') not in (None,str(req.base_url).rstrip('/')):
            return JSONResponse({'detail':'origin'},403)
        if req.method=='POST' and req.headers.get('content-type','').split(';')[0].strip().lower()!='application/json':
            return JSONResponse({'detail':'json_only'},415)
        response=await call_next(req)
        response.headers.update({'Cache-Control':'no-store','Referrer-Policy':'no-referrer',
            'Content-Security-Policy':"default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
            'X-Content-Type-Options':'nosniff'})
        return response
    @app.exception_handler(RequestValidationError)
    async def invalid(req,exc):return JSONResponse({'detail':'invalid_input'},422)
    @app.get('/')
    async def index():return FileResponse(BASE/'static/index.html')
    @app.get('/app.js')
    async def js():return FileResponse(BASE/'static/app.js',media_type='application/javascript')
    @app.get('/health/live')
    async def live():return JSONResponse({'live':not app.state.runner.done()},503 if app.state.runner.done() else 200)
    @app.get('/health/ready')
    async def ready():return JSONResponse({'status':broker.status},200 if broker.status=='ready' and not app.state.runner.done() else 503)
    @app.get('/stats')
    async def stats():return broker.snapshot()
    @app.get('/metrics',response_class=PlainTextResponse)
    async def metrics():
        s=broker.snapshot()
        lines=[f"feelody_{k} {s[k]}" for k in ('waiting','active','max_waiting')]
        lines.append(f"feelody_ready {int(s['status']=='ready')}")
        for k in ['accepted','done','expired','timeout','failed','cancelled','full','rate_limited','unavailable','capacity','restarts','quick_done','quick_busy','quick_limited','quick_failed']:
            lines.append(f'feelody_{k}_total {broker.count[k]}')
        for k in ('p50_ms','p95_ms'):
            if s[k]!=None:lines.append(f"feelody_run_{k} {s[k]}")
        return '\n'.join(lines)+'\n'
    @app.post('/quick')
    async def quick_search(body:Query):
        nonlocal quick_active
        if quick is None:raise HTTPException(409,'use_jobs')
        while quick_events and now()-quick_events[0]>=60: quick_events.popleft()
        if len(quick_events)>=quick_rate:
            broker.count['quick_limited']+=1
            raise HTTPException(429,'quick_limit',headers={'Retry-After':str(max(1,math.ceil(60-now()+quick_events[0])))})
        if quick_active>=2:
            broker.count['quick_busy']+=1
            raise HTTPException(503,'quick_busy',headers={'Retry-After':'1'})
        quick_active+=1
        quick_events.append(now())
        started=now()
        async def execute():
            nonlocal quick_active
            try:
                result=await asyncio.to_thread(quick.search,body.diary,lambda s:None)
                broker.count['quick_done']+=1
                return dict(state='done',stage='done',result=result,mode='bm25',wait_ms=0,run_ms=round(1000*(now()-started)))
            except Exception:
                broker.count['quick_failed']+=1
                return None
            finally:quick_active-=1
        result=await asyncio.shield(execute())
        if result is None:raise HTTPException(503,'quick_failed')
        return result
    @app.post('/jobs',status_code=202)
    async def submit(body:Query):return broker.admit(body.diary)
    def get_job(key):
        broker.sweep()
        if key not in broker.jobs:raise HTTPException(404,'unknown_job')
        return broker.jobs[key]
    @app.get('/jobs/{key}')
    async def job(key:str):return broker.view(get_job(key))
    @app.delete('/jobs/{key}')
    async def delete(key:str):
        j=get_job(key)
        if j.state=='running':raise HTTPException(409,'already_running')
        if j.state=='queued':
            broker.q.remove(j)
            broker.finish(j,'cancelled')
        del broker.jobs[key]
        return {"deleted":True}
    return app
