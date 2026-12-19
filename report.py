"""Rebuild the APUB panels and tables from replication-level outcomes."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from apubexp.storage import read_json,atomic
ROOT=Path(__file__).resolve().parent
APUB={'pb_apub','wlb_apub'}

def save(path,rows):
    def writer(f):
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    atomic(path,writer)

def key(r):
    return (r['method'],int(r['instance']),int(r['N']),float(r['level']) if r['level']!='' else None)

def stats(rows):
    groups=defaultdict(list)
    for r in rows:
        m,i,n,g=key(r)
        groups[m,n,g].append(r)
    out=[]
    for (m,n,g),group in sorted(groups.items()):
        v=np.array([float(r['regret']) for r in group])
        out.append(dict(method=m,N=n,level=g,count=len(v),mean_regret=v.mean(),
                        p20=np.percentile(v,20),p80=np.percentile(v,80),
                        coverage=np.mean([int(r['covered']) for r in group])))
    return out

def summarize(run,task):
    rows=[]
    for path in sorted(run.glob('bootstrap/*/*/N*/*/gamma_*/result.json')):
        r=read_json(path)
        row={k:r[k] for k in ('family','instance','N','method','B','objective','true_cost','oracle_cost','regret','status')}
        row.update(level=r['gamma'],covered=int(r['covered']),gap=r['stages'][-1]['optimization_gap'])
        rows.append(row)
    if not rows: raise ValueError('No results found')
    save(run/'results.csv',rows)
    save(run/'summary.csv',stats(rows))
    print(len(rows),'completed decisions:',run/'summary.csv')
    return rows

def render(family,out,records):
    if any(r['family'] != family for r in records):
        raise ValueError('Wrong demand family')
    expected={(m,i,n,j/10) for m in APUB for i in range(1,31)
              for n in (100,200,1000) for j in range(9)}
    if len(records)!=len(expected) or {key(r) for r in records}!=expected:
        raise ValueError('Missing, duplicate or unexpected decisions')
    rows=stats(records)
    (out/'figures').mkdir(parents=True,exist_ok=True)
    save(out/f'{family}_summary.csv',rows)
    fig=out/'figures'/f'mixed_{family}_results.pdf'
    from displays import plot, write_table
    plot(rows,fig,family)
    with (out/f'tables_{family}.tex').open('w',encoding='utf-8',newline='') as stream:
        write_table(rows,stream,family)
    print(family,'APUB outputs:',out)
