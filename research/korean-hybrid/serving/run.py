"""Start one local ASGI worker. Open the browser only when HTTP is responding."""
import os, sys, webbrowser, threading, multiprocessing, time
from urllib.request import build_opener, ProxyHandler

def launch(port):
    base=f'http://127.0.0.1:{port}'
    local=build_opener(ProxyHandler({}))
    until=time.monotonic()+90
    while time.monotonic()<until:
        try:
            with local.open(base+'/health/live',timeout=1) as res:
                if res.status==200:
                    webbrowser.open(base)
                    return
        except OSError:
            time.sleep(.25)

if __name__=='__main__':
    multiprocessing.freeze_support()
    os.environ.setdefault("OMP_NUM_THREADS","4")
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    os.environ["HF_HUB_OFFLINE"]="1"
    if '--hybrid' in sys.argv:os.environ['FEEL_MODE']='hybrid'
    import uvicorn
    port=int(os.getenv("FEEL_PORT","8787"))
    if "--open" in sys.argv:
        threading.Thread(target=launch,args=(port,),daemon=True).start()
    uvicorn.run('server:create_app',factory=True,host=os.getenv('FEEL_HOST','127.0.0.1'),port=port,
        log_level='info',access_log=False,workers=1,proxy_headers=False,limit_concurrency=128,timeout_keep_alive=4)
