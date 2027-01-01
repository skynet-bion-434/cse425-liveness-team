import os,sys,json,tempfile,subprocess
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,R)
t=tempfile.mkdtemp(); o=tempfile.mkdtemp(); e=dict(os.environ,CS_CACHE=t,CS_OUT=o,PYTHONPATH=R)
from src import synth; synth.make(t,n=(96,40,80))
def sh(*a): r=subprocess.run([sys.executable,*a],cwd=R,env=e,capture_output=True,text=True); print(r.stdout[-1200:]); assert r.returncode==0,r.stderr[-2000:]; return r
sh('run.py','--val-only','--arch','ref','--epochs','2'); sh('run.py','--val-only','--arch','deep','--epochs','2'); sh('run.py','--compare')
assert not os.path.exists(f'{o}/metrics.json')
sh('run.py','--arch','deep','--epochs','3','--patience','2')
m=json.load(open(f'{o}/metrics.json'))
for k in('BPCER','APCER','ACER','APCER3D','tau','params'): assert m[k] is not None
assert m['arch']=='deep' and 0<=m['tau']<=1 and m['n_3d']>0
r=subprocess.run([sys.executable,'run.py','--epochs','1'],cwd=R,env=e,capture_output=True,text=True); assert r.returncode!=0 and 'already scored' in (r.stdout+r.stderr)
sh('run.py','--table')
for f in('error_curve.png','test_scores.csv','train_history.csv','best.pt'): assert os.path.exists(f'{o}/{f}'),f
print('smoke ok')
