import os,sys,tempfile,subprocess
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,R)
t=tempfile.mkdtemp(); o=tempfile.mkdtemp(); e=dict(os.environ,CS_CACHE=t,CS_OUT=o,PYTHONPATH=R)
from src import synth; synth.make(t,n=(96,40,80))
for a in(['run.py','--arch','ref','--epochs','2'],['src/gradcam.py']):
    r=subprocess.run([sys.executable,*a],cwd=R,env=e,capture_output=True,text=True); print(r.stdout[-300:]); assert r.returncode==0,r.stderr[-2000:]
for f in('gradcam_live_rejected.png','gradcam_mask_accepted.png','error_frames.csv'): assert os.path.exists(f'{o}/{f}'),f
print('part5 ok')
