"""Read private archives locally. Emit only a sorted multiset of numerical grades to stdout."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

def sha(data):
    return hashlib.sha256(data).hexdigest()

def read(z, name):
    return json.loads(z.read(name + '.json'))

def records(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = csv.reader(f)
        next(rows)
        yield from rows

def build(root, policy):
    backup = root / 'FEELoDY_GPU_Backup_v1.zip'
    blind = root / 'blind_emotion_aa453b5298d7_scored.csv'
    assert sha(backup.read_bytes()) == '084afd17d3a2222bbaf2124b152a793554cb229ed1b61d1fed5df41333ca3e6e'
    assert sha(blind.read_bytes()) == '59238f1466ae24bea4264096895caa0e3a7505e5e1a3dac00b131ddf783aed33'
    folder = 'emotion_dev60_v1/retrieval_v1/'
    with ZipFile(backup) as z:
        source = read(z, 'emotion_dev60_v1/FEELoDY_dev60_grades')
        key = read(z, folder + 'blind_key_aa453b5298d7')
        ranks = read(z, folder + 'rankings')
        spec = read(z, folder + 'run_spec')
    with ZipFile(root / 'FEELoDY_restore60.zip') as z:
        raw = read(z, 'comparison')['rows']
    with ZipFile(root / 'FEELoDY_S012_results.zip') as z:
        prompts = read(z, 'rankings')
        changed = read(z, 'config')
    for field in ('diary_hashes', 'matrix_sha256'):
        assert changed[field] == spec[field]
    ids = set(spec['diary_hashes'])
    assert len(ids) == 60 and set(raw) == ids
    labels = {}
    disputed = set()
    for j in source['judgments']:
        score = j['human_grade']
        if score is None:
            disputed.add((j["diary_id"], j["lyric_group_id"]))
            hist = j['human_records']
            score = hist['BGE'] if policy == 'bge' else next(v for k,v in hist.items() if k != 'BGE')
        labels[j['diary_id'], j['lyric_group_id']] = score
    def add(d, lyric, grade):
        pair = (d, sha(lyric.encode()))
        assert grade in ('0','1','2','3')
        assert pair in disputed or labels.get(pair, int(grade)) == int(grade)
        disputed.discard(pair)
        labels[pair] = int(grade)
    by_hash = {h:d for d,h in spec['diary_hashes'].items()}
    assert len(by_hash) == 60
    for d, token, diary, lyric, grade in records(blind):
        assert key[token] == [d,sha(lyric.encode())] and by_hash[sha(diary.encode())] == d
        add(d, lyric, grade)
    for filename in ('FEELoDY_R1_70_scored.csv','FEELoDY_R2_scored.csv','FEELoDY_R3_scored.csv'):
        for _, diary, lyric, grade in records(root / filename):
            add(by_hash[sha(diary.encode())], lyric, grade)
    rows = []
    for d in ids:
        def top(data):
            return [r['group'] for r in data[d][:3]]
        assert top(ranks['Emotion-Both']) == top(prompts['S0'])
        groups = [raw[d]['A'],top(ranks['Emotion-Lyrics']),*(top(prompts[k]) for k in ('S0','S1','S2'))]
        assert all(len(g)==len(set(g))==3 for g in groups)
        rows.append(tuple(str(labels.get((d,g),'')) for run in groups for g in run))
    return sorted(rows)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--policy',choices=['old','bge'],default='old')
    args = parser.parse_args()
    out = csv.writer(sys.stdout,lineterminator='\n')
    rows = build(args.folder,args.policy)
    out.writerow([f'{name}_{i}' for name in ('raw','lyrics','S0','S1','S2') for i in (1,2,3)])
    out.writerows(rows)
