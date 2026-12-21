import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from integration import IntegratedEnv,ROOT,compute_metrics
from trainer import Trainer,Config

def data(dataset,seed):
    if dataset=='demo':
        X,y=make_classification(n_samples=900,n_features=20,n_informative=6,n_redundant=5,weights=[.88,.12],random_state=seed)
        Xtr,Xrest,ytr,yrest=train_test_split(X,y,test_size=.4,stratify=y,random_state=seed)
        Xv,Xt,yv,yt=train_test_split(Xrest,yrest,test_size=.5,stratify=yrest,random_state=seed)
        s=StandardScaler().fit(Xtr)
        return s.transform(Xtr),ytr,s.transform(Xv),yv,s.transform(Xt),yt,1
    with np.load(ROOT/'data/processed'/dataset/'arrays.npz') as a:
        Xtr,ytr,Xv,yv,Xt,yt=[a[k] for k in ('train_X','train_y','val_X','val_y','test_X','test_y')]
    labels,counts=np.unique(ytr,return_counts=True); target=int(labels[np.argmin(counts)])
    return Xtr,(ytr==target).astype(int),Xv,(yv==target).astype(int),Xt,(yt==target).astype(int),target

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def run(a):
    torch.set_num_threads(1)
    X,y,Xv,yv,Xt,yt,target=data(a.dataset,a.seed)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    rows=[]; traces=[]; updates=[]
    for mode in ('static','fs_only','da_only','joint'):
        env=IntegratedEnv(X,y,Xv,yv,model=a.model,seed=a.seed,horizon=a.horizon)
        cfg=Config(updates=a.updates,episodes_per_update=a.episodes,seed=a.seed)
        trainer=Trainer(env,cfg,mode)
        if mode!='static':
            for u in range(cfg.updates):
                rollout,log=trainer.collect(u); stats=trainer.update(rollout)
                traces.extend(dict(mode=mode,**r) for r in log); updates.append(dict(mode=mode,update=u,**stats))
            torch.save(dict(fs=trainer.fs.state_dict(),da=trainer.da.state_dict(),critic=trainer.critic.state_dict(),config=vars(cfg)),out/f'{mode}.pt')
        obs,_=env.reset(seed=a.seed+10000); best=None
        while True:
            key=(env.last['macro_f1'],env.last['gmean'],-int(env.mask.sum()))
            if best is None or key>best[0]: best=(key,env.classifier,env.mask.copy(),env.n_synth,dict(env.last))
            if mode=='static' or not env.agents: break
            actions,*_=trainer.action(obs,deterministic=True); obs,*_=env.step(actions)
        _,clf,mask,n_synth,val=best
        p=clf.predict_proba(Xt[:,mask])[:,1]; m=compute_metrics(yt,(p>=.5).astype(int),p)
        rows.append(dict(dataset=a.dataset,model=a.model,seed=a.seed,target_label=target,mode=mode,**m,feature_reduction=1-float(mask.mean()),n_features=int(mask.sum()),n_synth=n_synth,val_macro_f1=val['macro_f1']))
        print(rows[-1],flush=True)
    write_csv(out/'comparison.csv',rows)
    if traces: write_csv(out/'rollouts.csv',traces); write_csv(out/'updates.csv',updates)
    (out/'run_config.json').write_text(json.dumps(vars(a),indent=2))
    from plot_results import plot
    plot(out)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['demo','fraud','healthcare','network'],default='demo'); p.add_argument('--model',choices=['lightgbm','xgboost'],default='lightgbm'); p.add_argument('--seed',type=int,default=42); p.add_argument('--updates',type=int,default=10); p.add_argument('--episodes',type=int,default=4); p.add_argument('--horizon',type=int,default=10); p.add_argument('--output',required=True); run(p.parse_args())
