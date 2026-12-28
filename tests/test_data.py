import os,sys,tempfile
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
t=tempfile.mkdtemp(); os.environ['CS_CACHE']=t
from src import synth,data
synth.make(t)
Xs,ds={},{}
for sp in('train','val','test'): Xs[sp],ds[sp]=data.load(sp); assert Xs[sp].shape[1:]==(112,112,3) and len(Xs[sp])==len(ds[sp])
for a,b in(('train','val'),('train','test'),('val','test')): assert not set(ds[a].subject)&set(ds[b].subject)
assert ds['test'].is_mask.sum()>0
x,y=next(iter(data.make_loader(Xs['train'],ds['train'],True,32))); assert x.shape==(32,3,112,112) and x.max()<=1 and y.shape==(32,)
data.counts(); print('part1 ok')
