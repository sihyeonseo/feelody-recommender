"""Offline check of the published top-three grades. Only Python's standard library is needed."""
import csv
from math import comb
from pathlib import Path
import sys

def success(scores):
    if any(x in ('2','3') for x in scores):
        return True
    return None if '' in scores else False

def exact(w, l):
    n = w + l
    return min(1, 2*sum(comb(n, i) for i in range(min(w,l)+1))/2**n)

def report(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        data = list(reader)
    assert len(data)==60 and all(v in ('','0','1','2','3') for row in data for v in row.values())
    results = {}
    for name in ('raw','lyrics','S0','S1','S2'):
        rows = [[r[f'{name}_{k}'] for k in range(1,4)] for r in data]
        for k in (1,3):
            values = [success(row[:k]) for row in rows]
            results[name,k] = values
            print(name, k, 'hits',values.count(True),'unknown',values.count(None))
    for k in (1,3):
        pairs = list(zip(results['raw',k],results['S0',k]))
        assert all(None not in pair for pair in pairs)
        w,l = pairs.count((False,True)),pairs.count((True,False))
        print('raw -> S0',k,'gains',w,'losses',l,'exact p',exact(w,l))
    misses = [i for i, hit in enumerate(results['S0',3]) if not hit]
    recovered = sum(results['raw',3][i] or results['lyrics',3][i] for i in misses)
    assert (len(misses), recovered) == (27,4)
    print('S0 top-three misses',len(misses),'hits from at least one alternative input',recovered)
    for name, expected in [('raw',(12,23)),('lyrics',(16,27)),('S0',(21,33)),('S1',(None,31)),('S2',(None,30))]:
        for k,n in zip((1,3),expected):
            if n is not None:
                assert results[name,k].count(True)==n and None not in results[name,k]

if __name__=='__main__':
    report(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('grades.csv'))
