"""Cooperative PPO: independent actors, one shared centralized value function."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical
from integration import FS, DA, FeatureSelectionActor, DAPolicyNetwork, Agent2Config, DAActionSpace, decode_da

@dataclass
class Config:
    updates: int = 10
    episodes_per_update: int = 4
    epochs: int = 4
    batch_size: int = 32
    lr: float = 3e-4
    discount: float = .99
    gae_lambda: float = .95
    clip: float = .2
    entropy: float = .01
    seed: int = 42


def gae(rewards, values, next_values, terminated, done, gamma=.99, lam=.95):
    """Bootstrap time limits but never propagate advantages across episode resets."""
    out = np.zeros(len(rewards), dtype=np.float32)
    carry = 0.
    for i in reversed(range(len(rewards))):
        delta = rewards[i] + gamma * next_values[i] * (1-terminated[i]) - values[i]
        carry = delta + gamma * lam * (1-done[i]) * carry
        out[i] = carry
    return out, out + np.asarray(values, dtype=np.float32)


class Trainer:
    def __init__(self, env, cfg, mode='joint'):
        self.env, self.cfg, self.mode = env, cfg, mode
        torch.manual_seed(cfg.seed); self.rng = np.random.default_rng(cfg.seed)
        self.fs = FeatureSelectionActor()
        self.space = DAActionSpace(Agent2Config(n_clusters=env.K, use_local_critic=False))
        self.da = DAPolicyNetwork(env.da_obs_dim, self.space.n_actions, use_local_critic=False)
        self.critic = nn.Sequential(nn.Linear(env.state_dim, 128), nn.Tanh(), nn.Linear(128,64), nn.Tanh(), nn.Linear(64,1))
        self.params = list(self.fs.parameters()) + list(self.da.parameters()) + list(self.critic.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=cfg.lr)
        sizes = np.bincount(env.train_cluster[env.y_train == 1], minlength=env.K)
        self.valid = torch.as_tensor(self.space.valid_action_mask(sizes), dtype=torch.bool)

    def distributions(self, fs, da):
        f = Bernoulli(logits=self.fs(fs))
        logits, _ = self.da(da)
        d = Categorical(logits=logits.masked_fill(~self.valid, -1e9))
        return f,d

    @torch.no_grad()
    def action(self, obs, deterministic=False):
        fs, da = (torch.as_tensor(obs[a], dtype=torch.float32) for a in (FS,DA))
        f,d = self.distributions(fs,da)
        mask = (f.probs >= .5).float() if deterministic else f.sample()
        aid = d.probs.argmax() if deterministic else d.sample()
        if self.mode == 'da_only': mask = torch.ones_like(mask)
        if self.mode == 'fs_only': aid = torch.zeros_like(aid)
        return {FS:mask.numpy().astype(np.int8), DA:decode_da(self.space, aid.item(), self.env)}, mask.numpy(), int(aid), float(f.log_prob(mask).sum()), float(d.log_prob(aid))

    def collect(self, update):
        rows=[]; logs=[]
        for ep in range(self.cfg.episodes_per_update):
            obs,_ = self.env.reset(seed=self.cfg.seed + update*self.cfg.episodes_per_update + ep)
            while self.env.agents:
                state = self.env.state().copy()
                with torch.no_grad(): value = float(self.critic(torch.tensor(state)).item())
                actions,mask,aid,lf,ld = self.action(obs)
                nxt,r,term,trunc,info = self.env.step(actions)
                with torch.no_grad(): nv = float(self.critic(torch.tensor(self.env.state())).item())
                rows.append((obs[FS],obs[DA],state,mask,aid,lf,ld,r[FS],value,nv,term[FS],term[FS] or trunc[FS]))
                logs.append({k:info[FS][k] for k in ('macro_f1','gmean','pr_auc','feature_reduction','reward','n_synth','method','forced_feature')})
                logs[-1].update(update=update,episode=ep,t=info[FS]['t'],actual_method=self.env.team_augmenter.actual_method)
                obs=nxt
        return rows,logs

    def update(self, rows):
        fs,da,s,mask,aid,lf,ld,r,v,nv,term,done=map(np.asarray,zip(*rows))
        adv,ret=gae(r,v,nv,term,done,self.cfg.discount,self.cfg.gae_lambda)
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        fs,da,s,mask,lf,ld,adv,ret=[torch.tensor(x,dtype=torch.float32) for x in (fs,da,s,mask,lf,ld,adv,ret)]
        aid=torch.tensor(aid,dtype=torch.long)
        stats=[]
        for _ in range(self.cfg.epochs):
            for start in range(0,len(rows),self.cfg.batch_size):
                # one permutation per epoch, created below for the first minibatch
                if start==0: order=self.rng.permutation(len(rows))
                i=order[start:start+self.cfg.batch_size]
                f,d=self.distributions(fs[i],da[i]); loss=0.
                for active,new,old,entropy in [(self.mode!='da_only',f.log_prob(mask[i]).sum(-1),lf[i],f.entropy().mean(-1)),(self.mode!='fs_only',d.log_prob(aid[i]),ld[i],d.entropy())]:
                    if active:
                        ratio=(new-old).exp()
                        loss=loss-torch.minimum(ratio*adv[i],ratio.clamp(1-self.cfg.clip,1+self.cfg.clip)*adv[i]).mean()-self.cfg.entropy*entropy.mean()
                vl=(self.critic(s[i]).squeeze(-1)-ret[i]).square().mean()
                loss=loss+.5*vl
                if not torch.isfinite(loss): raise FloatingPointError('nonfinite PPO loss')
                self.optimizer.zero_grad(); loss.backward(); grad=nn.utils.clip_grad_norm_(self.params,.5); self.optimizer.step()
                stats.append((float(loss.detach()),float(vl.detach()),float(grad)))
        return dict(zip(('loss','value_loss','gradient_norm'),np.mean(stats,axis=0).tolist()))
