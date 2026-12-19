"""Reproduce the two parametric APUB methods in the ICLR paper."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse, json, platform
from pathlib import Path
from apubexp.storage import locked, read_json, write_json, file_hash, environment, fingerprint
from design import prepare
from bootstrap_engine import run_case
ROOT=Path(__file__).resolve().parent
from report import summarize,render

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generate-only',action='store_true',help='Simulate inputs without fitting or optimization')
    p.add_argument('--family',choices=['normal','lognormal','both'],default='both')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--instances',type=int,nargs='+')
    p.add_argument('--sample-sizes','--N',type=int,nargs='+')
    p.add_argument('--levels',type=float,nargs='+')
    p.add_argument('--methods','--bootstrap-methods',choices=['pb','wlb','wb'],nargs='+',default=['pb','wlb'])
    p.add_argument('--run',type=Path,default=ROOT/'runs')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--analyze',action='store_true')
    a=p.parse_args()
    if a.workers<1: p.error('Use positive workers')
    tasks=['normal','lognormal'] if a.family=='both' else [a.family]
    if a.generate_only and (a.analyze or a.smoke):
        p.error('--generate-only cannot be combined with --smoke or --analyze')
    for task in tasks:
        cfg=json.loads((ROOT/'configs'/f'{task}.json').read_text())
        run=a.run.resolve()/('smoke' if a.smoke else 'paper')/task
        ids=a.instances or ([1] if a.smoke else range(1,31))
        ns=a.sample_sizes or ([100] if a.smoke else cfg['sample_sizes'])
        levels=a.levels or ([.5] if a.smoke else cfg['levels'])
        if not set(ids)<=set(range(1,31)) or not set(ns)<=set(cfg['sample_sizes']) or not set(levels)<=set(cfg['levels']):
            p.error('Requested subset outside paper grid')
        if a.smoke:
            cfg.update(B=20,B_pool=20,bootstrap_increment=10,smoke_only=True)
        files=list(ROOT.glob('*.py'))+list((ROOT/'methods').glob('*.py'))+list((ROOT/'apubexp').rglob('*.py'))
        identity=dict(config=cfg,source={f.relative_to(ROOT).as_posix():file_hash(f) for f in files},
                      environment=environment())
        rid=fingerprint(identity)
        with locked(run):
            mp=run/'manifest.json'
            if mp.exists():
                if read_json(mp)!=identity: raise ValueError('Changed code, config or runtime. Choose a fresh --run.')
            elif a.analyze: raise ValueError('No existing run')
            else:
                write_json(mp,identity)
                write_json(run/'machine.json',dict(platform=platform.platform(),cpu=platform.processor(),workers=a.workers))
            if a.generate_only:
                prepare(run,cfg,rid,ids,ns,fit=False)
                print('Generated',task,'inputs in',run/'inputs')
                continue
            if not a.analyze:
                prepare(run,cfg,rid,ids,ns)
                for i in ids:
                    for n in ns:
                        for m in dict.fromkeys(a.methods):
                            if m=='wb': m='wlb'
                            run_case(task,n,levels,a.workers,run/'bootstrap',m+'_apub',instance=i,max_bootstrap=cfg['B_pool'],config=cfg,input_base=run/'inputs')
            fresh=summarize(run,task)
            if not a.smoke and len(fresh)==1620:
                render(task,run.parent/'outputs',fresh)
            else: print('Partial or smoke run. Full displays require all 1620 PB/WLB decisions per family.')
if __name__=='__main__': main()
