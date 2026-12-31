import os,sys,tempfile,numpy as np,pandas as pd
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.eval import *
s=np.array([.9,.8,.2,.1,.3,.7]); y=np.array([1,1,1,0,0,0]); m=np.array([0,0,0,0,0,1],bool)
b,a=rates(s,y,.5); assert abs(b-1/3)<1e-9 and abs(a-1/3)<1e-9
f=final(s,y,m,.5); assert f['APCER3D']==1 and f['mask_rejection']==0 and f['n_3d']==1 and f['FR']==1 and f['FA']==1 and abs(f['ACER']-1/3)<1e-9
t,e=pick_tau(np.array([.9,.8,.1,.2]),np.array([1,1,0,0])); assert e==0 and .2<t<=.8
assert final(s,y,np.zeros(6,bool),.5)['APCER3D'] is None
df=pd.DataFrame(dict(spoof_type=[0,0,0,1,7,10]))
g,ty=per_attack(s,df,.5); assert g['mask_3d']['fa']==1 and g['print']['fa']==0 and g['replay']['n']==1 and ty['3d_mask']['apcer']==1
p=os.path.join(tempfile.mkdtemp(),'m.json'); save_metrics({'a':1},p)
try: save_metrics({'a':2},p); raise SystemExit('overwrite allowed')
except FileExistsError: pass
save_metrics({'a':3},p,force=True)
sweep_curve(s,y,.5,p.replace('.json','.png')); assert os.path.exists(p.replace('.json','.png'))
print('part2 ok')
