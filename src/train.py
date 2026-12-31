import copy,numpy as np,torch,torch.nn as nn
from src.model import build_net
from src.data import make_loader
from src.eval import pick_tau
def dev0(): return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def predict(net,X,bs=256):
    d=next(net.parameters()).device; net.eval(); o=[]
    with torch.no_grad():
        for i in range(0,len(X),bs): o.append(torch.sigmoid(net(torch.from_numpy(X[i:i+bs]).to(d).permute(0,3,1,2).float()/255)).squeeze(1).cpu().numpy())
    return np.concatenate(o)
def fit(Xtr,dtr,Xva,dva,epochs=100,patience=10,lr=1e-3,bs=128,seed=0,verbose=True,arch='ref'):
    torch.manual_seed(seed); np.random.seed(seed); d=dev0(); net=build_net(arch).to(d)
    opt=torch.optim.Adam(net.parameters(),lr=lr); lf=nn.BCEWithLogitsLoss(); ld=make_loader(Xtr,dtr,True,bs); yv=dva.label.values
    best=dict(acer=9,tau=.5,epoch=0,state=None); bad=0; hist=[]
    for ep in range(1,epochs+1):
        net.train(); tl=0;n=0
        for x,y in ld:
            x,y=x.to(d),y.to(d); opt.zero_grad(); l=lf(net(x).squeeze(1),y); l.backward(); opt.step(); tl+=l.item()*len(x); n+=len(x)
        t,e=pick_tau(predict(net,Xva),yv); hist.append((ep,tl/n,e,t))
        if verbose: print(f'ep {ep} loss {tl/n:.4f} val_acer {e:.4f} tau {t:.3f}',flush=True)
        if e<best['acer']: best=dict(acer=e,tau=t,epoch=ep,state=copy.deepcopy(net.state_dict())); bad=0
        else:
            bad+=1
            if bad>=patience: break
    net.load_state_dict(best['state']); net.eval()
    return dict(net=net,tau=best['tau'],best_epoch=best['epoch'],stop_epoch=ep,val_acer=best['acer'],history=hist)

