import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from trainer import gae,Trainer,Config
from integration import IntegratedEnv,decode_da,FS,DA
from train_marl import data

def test_gae_boundaries():
    a,r=gae([1,2],[0,0],[10,10],[False,True],[True,True],.9,.95)
    np.testing.assert_allclose(a,[10,2]); np.testing.assert_allclose(r,a)

def test_integration():
    torch.set_num_threads(1)
    X,y,Xv,yv,*_=data('demo',42)
    e=IntegratedEnv(X,y,Xv,yv,horizon=2)
    t=Trainer(e,Config(episodes_per_update=1,epochs=2))
    o,_=e.reset(); assert e.state().shape==(3*e.F+3*e.K+8,)
    assert e.global_shap.last_result is not None and e.local_shap.last_result is not None
    a,*_=t.action(o); assert e.action_space(FS).contains(a[FS]); assert e.action_space(DA).contains(a[DA])
    a=decode_da(t.space,t.space.encode(0,'noise',.5),e)
    assert 0<=a['ratio'][0]<=1
    _,_,_,_,i=e.step({FS:np.ones(e.F,dtype=np.int8),DA:a}); assert i[FS]['n_synth']>0
    before=[p.detach().clone() for p in t.critic.parameters()]
    rows,_=t.collect(0); stats=t.update(rows)
    assert all(np.isfinite(list(stats.values())))
    assert any(not torch.equal(a,b) for a,b in zip(before,t.critic.parameters()))
