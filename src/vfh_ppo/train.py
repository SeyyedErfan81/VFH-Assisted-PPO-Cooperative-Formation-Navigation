"""Train pure PPO or hybrid PPO with identical seedable environments."""
import argparse,csv,json
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from .config import Config
from .env import FormationEnv,SCENARIOS
from .ppo import PPO,gae

def train(mode,scenario,steps,seed,out,cfg=Config()):
    if steps<1: raise ValueError("steps must be positive")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    env=FormationEnv(scenario,mode,cfg,seed,randomize=True)
    policy=PPO(cfg,seed);obs=env.reset()
    metadata=dict(mode=mode,scenario=scenario,seed=seed,environment_steps=steps,
                  config=asdict(cfg),provenance="new reference implementation experiment")
    (out/"run.json").write_text(json.dumps(metadata,indent=2))
    total=0;ep=0;ep_r=0.;ep_len=0
    with (out/"updates.csv").open("w",newline="") as uf, (out/"episodes.csv").open("w",newline="") as ef:
        updates=csv.DictWriter(uf,fieldnames=["env_steps","agent_steps","policy_loss","value_loss","clip_fraction"])
        episodes=csv.DictWriter(ef,fieldnames=["episode","env_steps","return","length","success","collision","formation_error","min_clearance"])
        updates.writeheader();episodes.writeheader()
        while total<steps:
            buffers=[[] for _ in range(8)]
            for _ in range(min(cfg.horizon,steps-total)):
                action,z,lp,val=policy.act(obs)
                nxt,r,done,info=env.step(action)
                vals=(obs,z,lp,val,np.full(env.n,r),policy.value(nxt),
                      np.full(env.n,info["terminated"],float),np.full(env.n,done,float))
                for b,x in zip(buffers,vals): b.append(x)
                obs=nxt;total+=1;ep_r+=r;ep_len+=1
                if done:
                    ep+=1
                    episodes.writerow(dict(episode=ep,env_steps=total,**{"return":ep_r},length=ep_len,
                                          **{k:info[k] for k in ("success","collision","formation_error","min_clearance")}))
                    obs=env.reset();ep_r=0.;ep_len=0
            o,z,lp,v,r,nv,term,done=map(np.asarray,buffers)
            adv,ret=gae(r,v,nv,term,done,cfg.gamma,cfg.gae_lambda)
            metrics=policy.update(o,z,lp,adv,ret)
            if not np.isfinite(list(metrics.values())).all(): raise FloatingPointError("Non-finite PPO losses")
            updates.writerow(dict(env_steps=total,agent_steps=total*env.n,**metrics))
            uf.flush();ef.flush()
            policy.save(out/"policy.npz")
            if total==steps or total%(cfg.horizon*20)==0:
                print(f"{mode}: {total}/{steps} env steps, {ep} completed episodes",flush=True)
    return policy

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("pure","hybrid"),default="hybrid")
    p.add_argument("--scenario",choices=SCENARIOS,default="static_dynamic")
    p.add_argument("--steps",type=int,default=25600,help="joint simulator steps (not agent transitions)")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out",type=Path,default=Path("runs/hybrid"))
    p.add_argument("--horizon",type=int,default=256)
    a=p.parse_args()
    train(a.mode,a.scenario,a.steps,a.seed,a.out,replace(Config(),horizon=a.horizon))
if __name__=="__main__": main()
