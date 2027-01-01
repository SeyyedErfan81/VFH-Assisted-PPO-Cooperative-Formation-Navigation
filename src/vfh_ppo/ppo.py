"""NumPy implementation of parameter-shared PPO with analytic backpropagation."""
import numpy as np
from .config import Config

class MLP:
    def __init__(self,layers,rng):
        self.params=[]
        for i,(a,b) in enumerate(zip(layers[:-1],layers[1:])):
            scale=np.sqrt(2/a) if i<len(layers)-2 else .01
            self.params.extend([rng.normal(0,scale,(a,b)),np.zeros(b)])
    def forward(self,x):
        states=[x]; pre=[]
        for i in range(0,len(self.params),2):
            z=x @ self.params[i]+self.params[i+1]
            pre.append(z)
            x=np.maximum(z,0) if i<len(self.params)-2 else z
            states.append(x)
        return x,(states,pre)
    def backward(self,g,cache):
        states,pre=cache
        grads=[None]*len(self.params)
        for k in reversed(range(len(pre))):
            if k<len(pre)-1: g=g*(pre[k]>0)
            grads[2*k]=states[k].T @ g
            grads[2*k+1]=g.sum(axis=0)
            g=g @ self.params[2*k].T
        return grads

class Adam:
    def __init__(self,params,lr,clip):
        self.params=params;self.lr=lr;self.clip=clip;self.t=0
        self.m=[np.zeros_like(p) for p in params]
        self.v=[np.zeros_like(p) for p in params]
    def step(self,grads):
        norm=np.sqrt(sum(np.sum(g*g) for g in grads))
        scale=min(1., self.clip/(norm+1e-12))
        self.t+=1
        for p,m,v,g in zip(self.params,self.m,self.v,grads):
            g=g*scale
            m[:]=.9*m+.1*g; v[:]=.999*v+.001*g*g
            p-=self.lr*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)

def gaussian_logp(z,mu,log_std):
    return (-.5*((z-mu)*np.exp(-log_std))**2-log_std-.5*np.log(2*np.pi)).sum(axis=-1)

def gae(reward,value,next_value,terminated,done,gamma=.99,lam=.95):
    """Time x agents. Bootstrap at time limit, but reset advantage across episodes."""
    delta=reward+gamma*next_value*(1-terminated)-value
    adv=np.zeros_like(delta)
    running=np.zeros(delta.shape[1])
    for t in reversed(range(len(delta))):
        running=delta[t]+gamma*lam*(1-done[t])*running
        adv[t]=running
    return adv,adv+value

class PPO:
    def __init__(self,cfg=Config(),seed=0):
        self.cfg=cfg; self.rng=np.random.default_rng(seed)
        self.actor=MLP([29,*cfg.hidden,2],self.rng)
        self.critic=MLP([29,*cfg.hidden,1],self.rng)
        self.log_std=np.full(2,cfg.init_log_std,float)
        self.actor_opt=Adam(self.actor.params+[self.log_std],cfg.actor_lr,cfg.max_grad_norm)
        self.critic_opt=Adam(self.critic.params,cfg.critic_lr,cfg.max_grad_norm)
    def act(self,obs,deterministic=False):
        mu,_=self.actor.forward(obs)
        z=mu if deterministic else mu+self.rng.normal(size=mu.shape)*np.exp(self.log_std)
        return np.tanh(z),z,gaussian_logp(z,mu,self.log_std),self.value(obs)
    def value(self,obs):
        return self.critic.forward(obs)[0][:,0]
    def update(self,obs,z,old_lp,adv,returns):
        c=self.cfg
        obs=obs.reshape(-1,29); z=z.reshape(-1,2)
        old_lp=old_lp.ravel(); adv=adv.ravel(); returns=returns.ravel()
        adv=(adv-adv.mean())/(adv.std()+1e-8)
        logs=[]
        for _ in range(c.epochs):
            perm=self.rng.permutation(len(obs))
            for start in range(0,len(obs),c.batch_size):
                idx=perm[start:start+c.batch_size]; x=obs[idx]; zz=z[idx]; a=adv[idx]
                mu,ac=self.actor.forward(x); lp=gaussian_logp(zz,mu,self.log_std)
                ratio=np.exp(np.clip(lp-old_lp[idx],-40,40))
                clipped=np.clip(ratio,1-c.clip,1+c.clip)
                active=~(((a>0)&(ratio>1+c.clip))|((a<0)&(ratio<1-c.clip)))
                g=(-a*ratio*active)/len(idx)
                standardized=(zz-mu)*np.exp(-self.log_std)
                gm=g[:,None]*standardized*np.exp(-self.log_std)
                gs=(g[:,None]*(standardized**2-1)).sum(axis=0)-c.entropy_coef
                self.actor_opt.step(self.actor.backward(gm,ac)+[gs])
                self.log_std[:]=np.clip(self.log_std,-5,2)
                pred,vc=self.critic.forward(x)
                residual=pred[:,0]-returns[idx]
                self.critic_opt.step(self.critic.backward((2*c.value_coef/len(idx)*residual)[:,None],vc))
                logs.append((-np.minimum(ratio*a,clipped*a).mean(),np.mean(residual**2),
                             np.mean(np.abs(ratio-1)>c.clip)))
        return dict(zip(("policy_loss","value_loss","clip_fraction"),np.mean(logs,axis=0).tolist()))
    def save(self,path):
        params={f"actor_{i}":p for i,p in enumerate(self.actor.params)}
        params.update({f"critic_{i}":p for i,p in enumerate(self.critic.params)})
        np.savez_compressed(path,log_std=self.log_std,**params)
    def load(self,path):
        with np.load(path,allow_pickle=False) as data:
            for name,net in (("actor",self.actor),("critic",self.critic)):
                for i,p in enumerate(net.params):
                    arr=data[f"{name}_{i}"]
                    if arr.shape!=p.shape: raise ValueError("checkpoint architecture mismatch")
                    p[:]=arr
            self.log_std[:]=data["log_std"]
