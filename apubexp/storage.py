"""Atomic, checksummed artifacts and portable one-writer locking."""
from contextlib import contextmanager
from pathlib import Path
import hashlib,json,os,tempfile,platform,time
import numpy as np
PACKAGE=Path(__file__).resolve().parents[1]
def plain(v):
    if isinstance(v,np.ndarray): return v.tolist()
    if isinstance(v,np.generic): return v.item()
    if isinstance(v,Path): return str(v)
    if isinstance(v,dict): return {k:plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [plain(x) for x in v]
    return v


def canonical(v): return json.dumps(plain(v),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def fingerprint(v): return hashlib.sha256(canonical(v)).hexdigest()
def file_hash(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


@contextmanager
def locked(run):
    """OS releases the lock even after Ctrl+C or a crash; no stale PID cleanup."""
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    f=(run/'.run.lock').open('a+b')
    f.seek(0,2)
    if f.tell()==0:f.write(b'0');f.flush()
    f.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        f.close();raise RuntimeError('Another phase is using this run directory; use one process per run.')
    try:yield
    finally:
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_UN)
        f.close()


def atomic(path,writer,binary=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb' if binary else 'w',**({} if binary else {'encoding':'utf-8','newline':''})) as f:
            writer(f);f.flush();os.fsync(f.fileno())
        # Windows can briefly deny replacement when a virus scanner, indexer, or
        # recently closed reader still holds the destination checkpoint.  The
        # temporary file is complete and fsynced at this point, so retrying only
        # the atomic replacement is safe and does not change checkpoint content.
        for attempt in range(8):
            try:
                os.replace(tmp,path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(.05 * (2 ** attempt))
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def write_json(path,value):
    obj=plain(value);obj={**obj,'checksum':fingerprint(obj)}
    atomic(path,lambda f:json.dump(obj,f,indent=2,allow_nan=False))


def read_json(path):
    obj=json.loads(Path(path).read_text(encoding='utf-8'))
    expected=obj.pop('checksum',None)
    if expected!=fingerprint(obj):raise ValueError(f'Checksum mismatch: {path}')
    return obj


def array_hash(arrays):
    h=hashlib.sha256()
    for key,a in sorted(arrays.items()):
        a=np.ascontiguousarray(a)
        h.update(canonical([key,a.dtype.str,a.shape]));h.update(a.tobytes())
    return h.hexdigest()


def save_npz(path,identity,inputs,**arrays):
    arrays={k:np.asarray(v) for k,v in arrays.items()}
    meta=dict(run_id=identity,inputs=inputs,array_sha256=array_hash(arrays))
    atomic(path,lambda f:np.savez_compressed(f,__meta__=json.dumps(meta),**arrays),binary=True)


def load_npz(path,identity,inputs=None):
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z['__meta__']))
        arrays={k:z[k].copy() for k in z.files if k!='__meta__'}
    if meta['run_id']!=identity or array_hash(arrays)!=meta['array_sha256']:
        raise ValueError(f'Corrupt or mismatched artifact: {path}')
    if inputs is not None and meta['inputs']!=inputs:raise ValueError(f'Input mismatch: {path}')
    return arrays



def source_hash():
    paths=sorted((PACKAGE/'apubexp').rglob('*.py'))+sorted(PACKAGE.glob('phase*.py'))
    return fingerprint({p.relative_to(PACKAGE).as_posix():file_hash(p) for p in paths})

def environment():
    import scipy,sklearn
    return dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__)

def open_run(run,config=None,create=False):
    run=Path(run);path=run/'run.json'
    cfg=json.loads(Path(config).read_text(encoding='utf-8-sig')) if config else None
    if path.exists():
        m=read_json(path)
        if cfg is not None and cfg!=m['config']: raise ValueError('Config changed: use a new run directory.')
        if m['source_hash']!=source_hash(): raise ValueError('Scientific code changed: use the original package or a new run.')
        if m['environment']!=environment(): raise ValueError('Runtime versions changed; restore recorded versions to resume.')
        return m['config'],m['run_id']
    if not create: raise FileNotFoundError('Run phase1_generate.py first.')
    if cfg is None: cfg=json.loads((PACKAGE/'configs/default.json').read_text())
    if cfg['schema']!=2 or cfg['K']!=3: raise ValueError('Unsupported schema/K')
    if cfg['sample_sizes']!=sorted(set(cfg['sample_sizes'])) or min(cfg['sample_sizes'])<3: raise ValueError('Bad sample sizes')
    if max(cfg['sample_sizes'])>cfg['master_N']: raise ValueError('master_N too small')
    if not all(0<x<1 for x in cfg['levels']): raise ValueError('CVaR levels must be in (0,1)')
    if max(cfg['apub']['stages'])>cfg['B_pool']: raise ValueError('B_pool too small')
    rid=fingerprint(dict(config=cfg,source=source_hash()))
    write_json(path,dict(config=cfg,run_id=rid,source_hash=source_hash(),environment=environment()))
    return cfg,rid

def rng(cfg,*keys): return np.random.default_rng(np.random.SeedSequence([cfg['seed'],*map(int,keys)]))
def folder(run,i,n=None):
    p=Path(run)/'instances'/f'{i:04d}'
    return p if n is None else p/f'N{n}'
def result_path(run,i,n,method,level=None):
    key=method if level is None else format(level,'.8g')
    return folder(run,i,n)/'solutions'/method/(key+'.json')
def load_data(run,rid,i,n):
    p=folder(run,i)/f'D{n}.npz'
    return load_npz(p,rid)['demand'],{'data':file_hash(p)}
def save_result(path,rid,inputs,**result): write_json(path,dict(run_id=rid,inputs=inputs,**result))
def cached_result(path,rid,inputs):
    if not path.exists(): return None
    v=read_json(path)
    if v['run_id']!=rid or v['inputs']!=inputs: raise ValueError('Solution input mismatch')
    return v
