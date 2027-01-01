import os,sys,glob,json,argparse,numpy as np,pandas as pd,torch
from src import data,model,train,eval as ev
p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=100); p.add_argument('--patience',type=int,default=10)
p.add_argument('--lr',type=float,default=1e-3); p.add_argument('--bs',type=int,default=128); p.add_argument('--seed',type=int,default=0)
p.add_argument('--arch',default='ref',choices=['ref','deep']); p.add_argument('--val-only',action='store_true'); p.add_argument('--compare',action='store_true')
p.add_argument('--force',action='store_true'); p.add_argument('--table',action='store_true'); a=p.parse_args()
out=os.environ.get('CS_OUT','results'); mp=f'{out}/metrics.json'; os.makedirs(out,exist_ok=True)
if a.table: print(ev.fmt_table(json.load(open(mp)))); sys.exit()
if a.compare:
    for f in sorted(glob.glob(f'{out}/val_*.json')): v=json.load(open(f)); print(f"{v['arch']:<5} seed {v['seed']} val_acer {v['val_acer']:.4f} tau {v['tau']:.3f} best_epoch {v['best_epoch']} params {v['params']}")
    sys.exit()
if not a.val_only and os.path.exists(mp) and not a.force: sys.exit(f'{mp} exists: test was already scored. use --force only for dev runs')
Xtr,dtr=data.load('train'); Xva,dva=data.load('val')
r=train.fit(Xtr,dtr,Xva,dva,a.epochs,a.patience,a.lr,a.bs,a.seed,arch=a.arch); net,tau=r['net'],r['tau']
if a.val_only:
    json.dump(dict(arch=a.arch,seed=a.seed,val_acer=r['val_acer'],tau=tau,best_epoch=r['best_epoch'],stop_epoch=r['stop_epoch'],params=model.n_params(net)),open(f'{out}/val_{a.arch}_s{a.seed}.json','w'),indent=2); sys.exit()
Xte,dte=data.load('test')
torch.save({'state':net.state_dict(),'tau':tau,'arch':a.arch},f'{out}/best.pt')
pd.DataFrame(r['history'],columns=['epoch','train_loss','val_acer','val_tau']).to_csv(f'{out}/train_history.csv',index=False)
s=train.predict(net,Xte); y=dte.label.values; m=dte.is_mask.values.astype(bool)
f=ev.final(s,y,m,tau); g,ty=ev.per_attack(s,dte,tau)
M=dict(arch=a.arch,seed=a.seed,tau=tau,best_epoch=r['best_epoch'],stop_epoch=r['stop_epoch'],val_acer=r['val_acer'],params=model.n_params(net),param_breakdown=model.breakdown(net),**f,per_group=g,per_type=ty,
    counts={sp:dict(live=int(d.label.sum()),attack=int((1-d.label).sum()),mask_3d=int(d.is_mask.sum())) for sp,d in(('train',dtr),('val',dva),('test',dte))})
ev.save_metrics(M,mp,True); dte.assign(score=s).to_csv(f'{out}/test_scores.csv',index=False)
ev.sweep_curve(s,y,tau,f'{out}/error_curve.png'); print(model.table(net)); print(ev.fmt_table(M))
