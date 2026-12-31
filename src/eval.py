import os,json,numpy as np
from src.labels import NAMES,GROUPS
G=np.linspace(0,1,1001)

def rates(s,y,t):
    a=s>=t; return float((~a[y==1]).mean()),float(a[y==0].mean())

def pick_tau(s,y):
    e=np.array([sum(rates(s,y,t))/2 for t in G]); i=np.flatnonzero(e==e.min())
    return float(G[i[len(i)//2]]),float(e.min())

def final(s,y,m,t):
    b,a=rates(s,y,t); n3=int(m.sum()); fa3=int((s[m]>=t).sum()); ap3=fa3/n3 if n3 else None
    return dict(BPCER=b,APCER=a,ACER=(a+b)/2,APCER3D=ap3,mask_rejection=None if ap3 is None else 1-ap3,
        n_live=int((y==1).sum()),n_attack=int((y==0).sum()),n_3d=n3,FR=int(round(b*(y==1).sum())),FA=int(round(a*(y==0).sum())),FA3D=fa3)

def _row(a,m):
    n=int(m.sum()); fa=int(a[m].sum()); return dict(n=n,fa=fa,apcer=fa/n if n else None)

def per_attack(s,df,t):
    st=df.spoof_type.values; a=s>=t
    return {k:_row(a,np.isin(st,v)) for k,v in GROUPS.items()},{v:_row(a,st==k) for k,v in NAMES.items() if k}

def sweep_curve(s,y,t,path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    r=np.array([rates(s,y,g) for g in G]); b,a=rates(s,y,t)
    plt.figure(figsize=(4.5,4)); plt.plot(r[:,1],r[:,0]); plt.scatter([a],[b],c='r',zorder=3,label=f'frozen tau={t:.3f}')
    plt.xlabel('APCER'); plt.ylabel('BPCER'); plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(path,dpi=200); plt.close()

def save_metrics(d,path,force=False):
    if os.path.exists(path) and not force: raise FileExistsError(f'{path} exists: test was already scored')
    os.makedirs(os.path.dirname(path) or '.',exist_ok=True); json.dump(d,open(path,'w'),indent=2)

def _p(x): return 'n/a' if x is None else f'{x:.4f}'

def fmt_table(m):
    L=[f"arch = {m.get('arch','ref')}   seed = {m.get('seed',0)}",f"tau (frozen on validation) = {m['tau']:.3f}   params = {m['params']}   best epoch = {m['best_epoch']}   stopped = {m['stop_epoch']}",
       f"test live = {m['n_live']}   test attack = {m['n_attack']}   test 3D-mask = {m['n_3d']}",
       f"BPCER = {_p(m['BPCER'])}   APCER = {_p(m['APCER'])}   ACER = {_p(m['ACER'])}",
       f"APCER3D = {_p(m['APCER3D'])}   3D-mask rejection = {_p(m['mask_rejection'])}",'','attack group    n    FA   APCER']
    for k,v in m['per_group'].items(): L.append(f"{k:<14} {v['n']:>5} {v['fa']:>5}  {_p(v['apcer'])}")
    L+=['','attack type     n    FA   APCER']
    for k,v in m['per_type'].items(): L.append(f"{k:<16}{v['n']:>5} {v['fa']:>5}  {_p(v['apcer'])}")
    return '\n'.join(L)
