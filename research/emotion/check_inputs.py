"""Check whether old Hybrid inputs can be paired with S0. Reads private files, prints counts only."""
import csv
import hashlib
import io
import json
import re
import sys
import unicodedata
from pathlib import Path
from zipfile import ZipFile

def digest(data):
    return hashlib.sha256(data).hexdigest()

def normalized(s):
    return re.sub(r'\s+', '', unicodedata.normalize('NFC',s))

def main(folder):
    with ZipFile(folder / 'FEELoDY_GPU_Backup_v1.zip') as backup:
        kit = backup.read('source_files/feelody_live_model_kit.zip')
        groups = json.loads(backup.read('emotion_catalog_v1/index/group_ids.json'))
        hashes = json.loads(backup.read('emotion_dev60_v1/retrieval_v1/run_spec.json'))['diary_hashes']
    with ZipFile(io.BytesIO(kit)) as archive:
        original = json.loads(archive.read('feelody-live/artifacts/b1_e5_v01/groups.json'))
    assert len(groups) == len(set(groups)) == 2242
    assert [g['lyric_group_id'] for g in original] == groups
    with ZipFile(folder / 'Feelody_A1_808f23c3bcaaa377(1).zip') as a1:
        config = json.loads(a1.read('config.json'))
    old = folder / 'feelody_modern_diary_eval_2022_2025.csv'
    assert digest(kit) == config['zip_sha']
    assert digest(old.read_bytes()) == config['csv_sha']
    with old.open(encoding='utf-8-sig', newline='') as f:
        old_text = {r['diary_id']:r['text'] for r in csv.DictReader(f)}
    with (folder / 'blind_emotion_aa453b5298d7_scored.csv').open(encoding='utf-8-sig',newline='') as f:
        reader = csv.reader(f)
        next(reader)
        new_text = {}
        for d, _, text, _, _ in reader:
            assert digest(text.encode()) == hashes[d]
            new_text[d] = text
    assert len(new_text) == len(hashes) == 60
    print('Same kit and ordered group IDs:',len(groups))
    print('Reconstructed S0 inputs:',len(new_text))
    for label, ids in [('A1 development',config['dev_ids']),('A4 reserved',config['reserved_ids'])]:
        texts = {normalized(old_text[d]) for d in ids}
        overlap = sum(normalized(t) in texts for t in new_text.values())
        print(label, len(ids), 'matching texts after NFC and whitespace removal:',overlap)

if __name__ == '__main__':
    main(Path(sys.argv[1]))
