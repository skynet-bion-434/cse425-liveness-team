import os,numpy as np,pandas as pd
def make(cache,n=(600,150,300),seed=0):
    os.makedirs(cache,exist_ok=True); r=np.random.RandomState(seed)
    for sp,m in zip(('train','val','test'),n):
        X=np.zeros((m,112,112,3),np.uint8); rows=[]
        for i in range(m):
            st=0 if i%2==0 else int(r.choice([1,2,3,4,5,6,7,8,9,10,10]))
            b=r.randint(60,120,(112,112,3))
            if st==0: b[30:80,30:80]+=70
            elif st==10: b[30:80,30:80]+=45
            else: b[:,:,0]+=50
            X[i]=np.clip(b,0,255); s=f'{sp}_{i%40}'
            rows.append((f'Data/{sp}/{s}/{"live" if st==0 else "spoof"}/{i}.png',s,st,int(st==0),int(st==10)))
        np.save(f'{cache}/{sp}_X.npy',X); pd.DataFrame(rows,columns=['key','subject','spoof_type','label','is_mask']).to_csv(f'{cache}/{sp}.csv',index=False)
