"""Create an isolated environment. No modifications to global packages."""
from pathlib import Path
import subprocess,os,sys,venv,platform
base=Path(__file__).resolve().parent
os.chdir(base)
if sys.version_info[:2] not in ((3,12),(3,13)):
    sys.exit('Use Python 3.12 or 3.13 (64 bit).')
hybrid='--hybrid' in sys.argv
env=base/'.feelody'
py=env/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
def run(*args):subprocess.run([str(py),*args],check=True)
if not py.is_file():venv.EnvBuilder(with_pip=True).create(env)
mark=env/('hybrid-v1.ok' if hybrid else 'quick-v1.ok')
if not mark.exists() or '--repair' in sys.argv:
    run('-m','pip','install','-r','hybrid.txt' if hybrid else 'requirements.txt')
    if hybrid:
        args=['-m','pip','install','torch==2.9.0']
        if platform.system()!='Darwin':args.extend(['--index-url','https://download.pytorch.org/whl/cpu'])
        run(*args)
    run('-m','pip','check')
    mark.touch()
os.environ['FEEL_MODE']='hybrid' if hybrid else 'bm25'
os.environ['FEEL_DEVICE']='cpu'
os.environ['FEEL_HOST']='127.0.0.1'
run('prepare.py',*(['--hybrid'] if hybrid else []))
if '--prepare-only' not in sys.argv:run('run.py','--open')
