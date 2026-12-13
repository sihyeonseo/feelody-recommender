"""Launch an isolated loopback server. Synthetic inputs. No diaries, keys or lyrics in reports."""
import sys,subprocess,os,time,asyncio,json,collections,socket
from pathlib import Path
import httpx

ROOT=Path(__file__).resolve().parents[1]
clock=time.perf_counter
examples=['오늘은 어렵게 준비한 면접에 합격해서 같이 고생한 친구를 생각하며 기뻐했다.',
 '오랜만에 친구를 만나서 밤새 웃었다. 집에 가는 길에 벌써 그리웠다.',
 '비가 내리고 아무 말도 하고 싶지 않다. 내일은 다시 힘을 내고 싶다.',
 '창밖으로 바람이 불었다. 좋아하는 사람을 만나러 가는 길이라 두근거린다.']
async def burst(base,mode):
    async with httpx.AsyncClient(base_url=base,timeout=10,trust_env=False) as c:
        for _ in range(900):
            try:
                r=await c.get('/health/ready')
                if r.status_code==200:break
                if r.json()['status']=='offline':raise RuntimeError('offline: check kit and weights')
            except httpx.ConnectError:pass
            await asyncio.sleep(.25)
        else:raise RuntimeError('startup timeout')
        async def send(i):
            t=clock()
            r=await c.post('/jobs',json={'diary':examples[i%4]+f' 오늘의 기록 {i+1}.'})
            return r,round((clock()-t)*1000,2)
        t=clock()
        replies=await asyncio.gather(*(send(i) for i in range(12)))
        keys=[r.json()['job'] for r,_ in replies if r.status_code==202]
        stats={'mode':mode,'requests':12,'statuses':dict(collections.Counter(r.status_code for r,_ in replies)),
               'post_ms':[ms for _,ms in replies],'rejected_ms':[ms for r,ms in replies if r.status_code==503],
               'retry_headers':[r.headers.get('retry-after') for r,_ in replies if r.status_code==503],
               'first_snapshot':(await c.get('/stats')).json()}
        print(stats,flush=True)
        # On a fast CPU a lexical request may finish before the last POST arrives.
        snap=stats['first_snapshot']
        assert len(keys)+len(stats['retry_headers'])==12 and all(stats['retry_headers'])
        assert snap['active']<=1 and snap['waiting']<=snap['max_waiting']==2 and len(keys)>=3
        assert len(keys)<=3+snap['counts'].get('done',0)

        if mode=='hybrid':
            fast=[]
            for i,(r,_) in enumerate(replies):
                if r.status_code!=503:continue
                start=clock()
                q=await c.post('/quick',json={'diary':examples[i%4]+f' 오늘의 기록 {i+1}.'})
                latency=round(1000*(clock()-start),2)
                assert q.status_code==200 and q.json()['mode']=='bm25' and q.json()['result']['song']
                fast.append(latency)
            stats['opt_in_sequential_bm25_http_ms']=fast
            stats['during_quick']=(await c.get('/stats')).json()
            print('quick',fast,stats['during_quick'],flush=True)
        async def watch(keys):
            done=[]; probes=[]; pending=set(keys)
            while pending and clock()-t<650:
                a=clock()
                live=await c.get('/health/live')
                assert live.status_code==200
                probes.append(round(1000*(clock()-a),2))
                for key in list(pending):
                    r=(await c.get('/jobs/'+key)).json()
                    if r['state'] not in ('queued','running'):
                        assert r['state']=='done' and r['result']['song'],r['state']
                        done.append({k:r[k] for k in ('state','wait_ms','run_ms')}|{'pool':r['result']['pool'],'stages_ms':r['result']['stages_ms']})
                        pending.remove(key)
                if pending:await asyncio.sleep(.5)
            assert not pending
            return done,probes
        stats['completed'],probes=await watch(keys)
        stats['live_probes']=len(probes)
        stats['live_max_ms']=max(probes)
        stats['drain_s']=round(clock()-t,3)
        r,_=await send(30)
        assert r.status_code==202
        stats['after_drain']=(await watch([r.json()['job']]))[0][0]
        stats['final']=(await c.get('/stats')).json()
        path=ROOT/'reports'/f'burst_{mode}.json'
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(stats,indent=2),encoding='utf-8')
        print(json.dumps(stats,indent=2))
if __name__=='__main__':
    mode='hybrid' if '--hybrid' in sys.argv else 'bm25'
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    env=dict(os.environ,FEEL_MODE=mode,FEEL_QUEUE='2',FEEL_HOST='127.0.0.1',FEEL_PORT=str(port),FEEL_RATE='30')
    p=subprocess.Popen([sys.executable,'run.py'],cwd=ROOT,env=env)
    try:asyncio.run(burst(f'http://127.0.0.1:{port}',mode))
    finally:
        p.terminate()
        try:p.wait(15)
        except subprocess.TimeoutExpired:p.kill()
