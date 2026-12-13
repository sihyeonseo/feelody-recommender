import os,time,sys,unittest,threading
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server import create_app
from engine import check_file,rank
from lexical import BM25

class Fake:
    """Test-only failure injection. Never selected by production startup."""
    def __init__(self,mode):
        self.device='test'
        self.groups=[1,2]
    def search(self,text,report):
        report('rerank')
        if text=='crash':os._exit(27)
        if text=='hang':time.sleep(12)
        if text=='pause':time.sleep(.45)
        if text=='slow':time.sleep(1.35)
        if text=='throw':raise ValueError("private_marker")
        return {'song':{'title':'ok','artist':'mock'},'pool':2,'stages_ms':{}}

class Checks(unittest.TestCase):
    def setUp(self):
        env=patch.dict(os.environ,FEEL_QUEUE='2',FEEL_RATE='30',FEEL_MODE='bm25',FEEL_TTL='1',FEEL_TIMEOUT='2',FEEL_WAIT='1')
        env.start();self.addCleanup(env.stop)
        self.app=create_app(Fake)
        self.c=self.enterContext(TestClient(self.app))
        self.until(lambda:self.c.get('/health/ready').status_code==200)
    def until(self,pred,seconds=15):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            if pred():return
            time.sleep(.04)
        self.fail('condition timed out')
    def send(self,text):return self.c.post('/jobs',json={'diary':text})
    def path(self,text):
        r=self.send(text);self.assertEqual(r.status_code,202)
        return '/jobs/'+r.json()['job']
    def wait(self,path,state):
        self.until(lambda:self.c.get(path).json().get('state')==state)
    def test_1_validation(self):
        for x in ['   ','a'*2001,12,None]:
            self.assertEqual(self.send(x).status_code,422)
        self.assertEqual(self.send('안'*9000).status_code,413)
        self.assertEqual(self.c.post('/jobs',content=b'null').status_code,415)
        self.assertEqual(self.c.post('/jobs',json={'diary':'a'},headers={'origin':'https://x.example'}).status_code,403)
        self.assertNotIn('secret',self.c.post('/jobs',json={'diary':'a','secret':'secret'}).text)
    def test_2_fifo_full_cancel_reuse(self):
        a,b,c=map(self.path,['pause','fast','fast'])
        self.assertEqual(self.c.get(c).json()['position'],2)
        r=self.send('extra');self.assertEqual(r.status_code,503);self.assertIn('retry-after',r.headers)
        self.assertEqual(self.c.delete(a).status_code,409)
        self.assertEqual(self.c.delete(b).status_code,200)
        self.assertEqual(self.c.get(b).status_code,404)
        d=self.path('fast');self.wait(d,'done');self.wait(c,'done')
        self.assertEqual(self.c.get('/stats').json()['counts']['done'],3)
    def test_3_expire(self):
        self.path('slow');q=self.path('fast')
        self.wait(q,'expired')
    def test_4_timeout_restart(self):
        self.app.state.broker.wait=20
        r=self.path('hang');q=self.path('fast')
        self.wait(r,'timeout');self.wait(q,'done')
        self.assertEqual(self.c.get('/stats').json()['counts']['restarts'],1)
    def test_5_crash_restart(self):
        r=self.path('crash');self.wait(r,'failed')
        self.until(lambda:self.c.get('/health/ready').status_code==200)
        self.wait(self.path('after'),'done')
    def test_6_purge(self):
        r=self.path('private_marker');self.wait(r,'done')
        for p in [r,'/stats','/metrics','/health/live']:
            self.assertNotIn('private_marker',self.c.get(p).text)
        self.until(lambda:self.c.get(r).status_code==404)
    def test_7_rate(self):
        self.app.state.broker.rate=1
        self.path('a')
        r=self.send('b');self.assertEqual(r.status_code,429);self.assertIn('retry-after',r.headers)
    def test_8_repeated_failures(self):
        for i in range(3):
            self.until(lambda:self.c.get('/health/ready').status_code==200)
            self.wait(self.path('throw'),'failed')
        self.until(lambda:self.c.get('/stats').json()['status']=='offline')
        self.assertEqual(self.send('no').status_code,503)
        self.assertEqual(self.c.get('/health/ready').status_code,503)
        self.assertEqual(self.c.get('/health/live').status_code,200)
    def test_9_health_while_busy(self):
        self.path('pause')
        self.assertIn('feelody_active 1',self.c.get('/metrics').text)
        self.assertEqual(self.c.get('/health/live').status_code,200)
    def test_10_clear(self):
        p=self.path('a');self.wait(p,'done')
        self.assertEqual(self.c.delete(p).status_code,200)
        self.assertEqual(self.c.get(p).status_code,404)

class Logic(unittest.TestCase):
    def test_rank(self):
        gs=[{'lyric_group_id':'b'},{'lyric_group_id':'a'}]
        self.assertEqual(rank([1,1],gs,1),[1])
        with self.assertRaises(ValueError):rank([float('nan'),1],gs,1)
    def test_lexical(self):
        bm=BM25([{'lyric_group_id':'a','lyrics_text':'그리움'},{'lyric_group_id':'b','lyrics_text':'산책'}])
        self.assertIsNone(bm.first('노을'))
        self.assertEqual(bm.first('산책'),1)
    def test_bad_artifact(self):
        with self.assertRaises(ValueError):check_file(Path(__file__),'0'*64)
