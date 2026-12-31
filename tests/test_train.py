import os,sys,tempfile
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
t=tempfile.mkdtemp(); os.environ['CS_CACHE']=t
from src import synth,data,model,train
synth.make(t)
assert model.n_params(model.build_net())==36129 and model.breakdown(model.build_net())==dict(conv=23584,w=12544,b=1,other=0)
Xt,dt=data.load('train'); Xv,dv=data.load('val')
for ar in('ref','deep'):
    r=train.fit(Xt[:96],dt[:96],Xv[:48],dv[:48],epochs=2,patience=2,verbose=False,arch=ar)
    s=train.predict(r['net'],Xv[:48]); assert s.shape==(48,) and 0<=s.min() and s.max()<=1 and 0<=r['tau']<=1 and 1<=r['best_epoch']<=r['stop_epoch']<=2
    print(ar,model.n_params(r['net']))
print(model.table(model.build_net())); print('part3 ok')

