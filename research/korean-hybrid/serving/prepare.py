"""Validate the private index, then optionally fetch the two pinned public models."""
import sys,os
from pathlib import Path
from engine import BASE, E5, RR, KIT, check_file, verify
def main():
    kit=Path(os.getenv('FEEL_KIT',BASE/'private/feelody_live_model_kit.zip'))
    check_file(kit,KIT)
    print('Index checksum OK.')
    if '--hybrid' not in sys.argv:return
    root=Path(os.getenv('FEEL_MODELS',BASE/'modelcache'))
    if '--check' not in sys.argv:
        os.environ.setdefault('HF_HUB_DISABLE_XET','1')
        from huggingface_hub import hf_hub_download
        for line in (BASE/'checksums.txt').read_text().splitlines():
            digest,rel=line.split()
            folder,name=rel.split('/')
            repo,rev=('intfloat/multilingual-e5-large',E5) if folder=='e5' else ('nlpai-lab/KURE-Reranker-nano',RR)
            try:check_file(root/rel,digest)
            except (FileNotFoundError,ValueError):
                print('Downloading',rel,flush=True)
                hf_hub_download(repo,name,revision=rev,local_dir=root/folder,token=False,force_download=(root/rel).exists())
    verify(root)
    print('Model files OK.')
if __name__=='__main__':main()
