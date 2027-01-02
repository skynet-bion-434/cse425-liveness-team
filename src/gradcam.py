import os,json,numpy as np,pandas as pd,torch,torch.nn.functional as F
from src import data
from src.model import build_net
def error_frames(df,s,tau,k=4):
    L=np.flatnonzero(df.label.values==1); L=L[np.argsort(s[L])][:k]
    M=np.flatnonzero(df.is_mask.values==1); M=M[np.argsort(-s[M])][:k]
    return L,M
def cam(net,x):
    acts={}; h=[m for m in net if isinstance(m,torch.nn.ReLU)][-1]
    def fh(m,i,o): acts['a']=o; o.register_hook(lambda g:acts.__setitem__('g',g))
    hk=h.register_forward_hook(fh)
    net.zero_grad(); net(x).sum().backward(); hk.remove()
    w=acts['g'].mean((2,3),keepdim=True); c=F.relu((w*acts['a']).sum(1,keepdim=True)); c=F.interpolate(c,size=x.shape[2:],mode='bilinear',align_corners=False)
    c=c.squeeze(1).detach().cpu().numpy(); return c/(c.max((1,2),keepdims=True)+1e-8)
def draw(net,X,idx,s,tau,title,path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    if len(idx)==0: return
    x=torch.from_numpy(X[idx]).permute(0,3,1,2).float()/255; c=cam(net,x)
    f,ax=plt.subplots(2,len(idx),figsize=(2.6*len(idx),5.4),squeeze=False)
    for j,i in enumerate(idx):
        ax[0,j].imshow(X[i]); ax[0,j].set_title(f'score {s[i]:.3f}\ntau {tau:.3f}',fontsize=8)
        ax[1,j].imshow(X[i]); ax[1,j].imshow(c[j],cmap='jet',alpha=.45)
        for r in(0,1): ax[r,j].axis('off')
    f.suptitle(title,fontsize=9); plt.tight_layout(); plt.savefig(path,dpi=170); plt.close()
def main():
    out=os.environ.get('CS_OUT','results'); ck=torch.load(f'{out}/best.pt',map_location='cpu'); tau=ck['tau']
    net=build_net(ck.get('arch','ref')); net.load_state_dict(ck['state']); net.eval()
    X,d=data.load('test'); sc=pd.read_csv(f'{out}/test_scores.csv'); assert (sc.key.values==d.key.values).all(); s=sc.score.values
    L,M=error_frames(d,s,tau)
    draw(net,X,L,s,tau,'live faces with the lowest scores (rejected if score < tau)',f'{out}/gradcam_live_rejected.png')
    draw(net,X,M,s,tau,'3D masks with the highest scores (accepted if score >= tau)',f'{out}/gradcam_mask_accepted.png')
    pd.DataFrame([dict(kind='live',key=d.key[i],spoof_type=int(d.spoof_type[i]),score=float(s[i]),rejected=bool(s[i]<tau)) for i in L]+
        [dict(kind='mask',key=d.key[i],spoof_type=10,score=float(s[i]),accepted=bool(s[i]>=tau)) for i in M]).to_csv(f'{out}/error_frames.csv',index=False)
    print('live rejected',int((s[L]<tau).sum()),'of',len(L),'| masks accepted',int((s[M]>=tau).sum()),'of',len(M))
if __name__=='__main__': main()
