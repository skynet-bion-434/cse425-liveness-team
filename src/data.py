import os,json,argparse,numpy as np,pandas as pd,torch
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from torch.utils.data import Dataset,DataLoader
from src.labels import NAMES,MASK3D
ROOT=os.environ.get('CS_ROOT','data/CelebA_Spoof')
META=os.environ.get('CS_META','metas/intra_test')
CACHE=os.environ.get('CS_CACHE','data/cache')
SEED=int(os.environ.get('CS_SEED',0))
SZ=112
def _e(k,d): return int(os.environ.get(k,d))
CAPL=dict(train=_e('CS_CAPL_TRAIN',40000),val=_e('CS_CAPL_VAL',6000),test=_e('CS_CAPL_TEST',0))
CAPA=dict(train=_e('CS_CAPA_TRAIN',5000),val=_e('CS_CAPA_VAL',600),test=_e('CS_CAPA_TEST',0))
COLS=['key','subject','spoof_type','label','is_mask']

def _labels(f): return json.load(open(os.path.join(ROOT,META,f)))

def _frame(js):
    r=[]
    for k,v in js.items():
        st=int(v[40]); assert 0<=st<=10,f'bad spoof type {st} for {k}'
        r.append((k,k.split('/')[-3],st,int(st==0),int(st==MASK3D)))
    return pd.DataFrame(r,columns=COLS)

def _cap(df,sp):
    o=[]
    for st,g in df.groupby('spoof_type'):
        if st==MASK3D: o.append(g); continue
        c=CAPL[sp] if st==0 else CAPA[sp]
        o.append(g.sample(min(len(g),c),random_state=SEED) if c>0 else g)
    return pd.concat(o).sort_values('key').reset_index(drop=True)

def _disjoint(a,b,c):
    for x,y in((a,b),(a,c),(b,c)):
        if set(x.subject)&set(y.subject): return False
    return True

def _split_frames():
    tr=_frame(_labels('train_label.json')); te=_frame(_labels('test_label.json'))
    subs=np.array(sorted(tr.subject.unique())); np.random.RandomState(SEED).shuffle(subs)
    vs=set(subs[:max(1,len(subs)//10)])
    va=tr[tr.subject.isin(vs)]; tr=tr[~tr.subject.isin(vs)]
    if not _disjoint(tr,va,te):
        if not os.environ.get('CS_RESPLIT'): raise SystemExit('official train/test share subjects; rerun with CS_RESPLIT=1 to resplit by subject')
        al=pd.concat([tr,va,te]); subs=np.array(sorted(al.subject.unique())); np.random.RandomState(SEED).shuffle(subs)
        n=len(subs); a,b=set(subs[:int(.8*n)]),set(subs[int(.8*n):int(.9*n)])
        tr,va=al[al.subject.isin(a)],al[al.subject.isin(b)]; te=al[~al.subject.isin(a|b)]
    assert _disjoint(tr,va,te),'subject overlap'
    return dict(train=_cap(tr,'train'),val=_cap(va,'val'),test=_cap(te,'test'))

def _crop(key):
    p=os.path.join(ROOT,key); im=Image.open(p).convert('RGB'); w,h=im.size; ok=1
    try:
        b=[float(t) for t in open(p.rsplit('.',1)[0]+'_BB.txt').read().split()[:4]]
        x,y,bw,bh=int(b[0]*w/224),int(b[1]*h/224),int(b[2]*w/224),int(b[3]*h/224)
        x0,y0,x1,y1=max(0,x),max(0,y),min(w,x+bw),min(h,y+bh)
        if x1-x0<8 or y1-y0<8: raise ValueError
        im=im.crop((x0,y0,x1,y1))
    except Exception: ok=0
    return np.asarray(im.resize((SZ,SZ),Image.BILINEAR)),ok

def build():
    os.makedirs(CACHE,exist_ok=True)
    for sp,df in _split_frames().items():
        X=np.zeros((len(df),SZ,SZ,3),np.uint8); bad=0
        with ThreadPoolExecutor(8) as ex:
            for i,(a,o) in enumerate(ex.map(_crop,df.key)):
                X[i]=a; bad+=1-o
                if i%20000==0: print(sp,i,len(df),flush=True)
        np.save(f'{CACHE}/{sp}_X.npy',X); df.to_csv(f'{CACHE}/{sp}.csv',index=False)
        print(sp,X.shape,'bbox fallbacks',bad,flush=True)

def meta(sp):
    if not os.path.exists(f'{CACHE}/{sp}.csv'): build()
    return pd.read_csv(f'{CACHE}/{sp}.csv')

def load(sp):
    d=meta(sp); return np.load(f'{CACHE}/{sp}_X.npy'),d

def counts():
    for sp in('train','val','test'):
        d=meta(sp); print(sp,'live',int(d.label.sum()),'attack',int((1-d.label).sum()),'3d_mask',int(d.is_mask.sum()),'subjects',d.subject.nunique())
    t=pd.concat([meta(s).assign(split=s) for s in('train','val','test')],ignore_index=True)
    t['type']=t.spoof_type.map(NAMES); print(pd.crosstab(t.type,t.split)[['train','val','test']])

class DS(Dataset):
    def __init__(self,X,y,train): self.X,self.y,self.t=X,y,train
    def __len__(self): return len(self.X)
    def __getitem__(self,i):
        x=torch.from_numpy(self.X[i]).permute(2,0,1).float()/255
        if self.t:
            if torch.rand(1)<.5: x=x.flip(2)
            x=(x*(0.8+0.4*torch.rand(1))).clamp(0,1)
        return x,torch.tensor(float(self.y[i]))

def make_loader(X,df,train,bs=128): return DataLoader(DS(X,df.label.values,train),batch_size=bs,shuffle=train,num_workers=_e('CS_WORKERS',2))

def probe():
    print('ROOT',ROOT,os.path.isdir(ROOT)); m=os.path.join(ROOT,META); print('META dir',m,os.path.isdir(m))
    for dp,_,fs in os.walk(ROOT):
        if dp.count(os.sep)-ROOT.count(os.sep)>2: continue
        print(dp,[f for f in fs if f.endswith('.json')][:6])
    for f in('train_label.json','test_label.json'):
        try:
            j=_labels(f); k=next(iter(j)); print(f,len(j),k,len(j[k]),j[k][40:44])
        except Exception as e: print(f,'ERR',e)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--probe',action='store_true'); p.add_argument('--build',action='store_true'); p.add_argument('--counts',action='store_true'); a=p.parse_args()
    if a.probe: probe()
    if a.build: build()
    if a.counts: counts()
