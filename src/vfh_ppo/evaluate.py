"""Evaluate saved policy on fixed scenarios; produce trajectory plots and metrics."""
import argparse,csv,json
from pathlib import Path
from dataclasses import replace
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from .config import Config
from .env import FormationEnv,SCENARIOS
from .ppo import PPO

def evaluate(mode,scenario,seed,out,checkpoint=None,max_steps=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg=replace(Config(),max_steps=max_steps) if max_steps else Config()
    env=FormationEnv(scenario,mode,cfg,seed,randomize=False)
    policy=PPO(cfg,seed)
    if checkpoint: policy.load(checkpoint)
    obs=env.observe()
    paths=[env.p.copy()]; obstacles=[env.obstacles.copy()]; total=0.; errors=[]; gaps=[]
    for _ in range(cfg.max_steps):
        a,*_=policy.act(obs,deterministic=True)
        obs,r,done,info=env.step(a)
        paths.append(env.p.copy());obstacles.append(env.obstacles.copy())
        total+=r;errors.append(info["formation_error"]);gaps.append(info["min_clearance"])
        if done: break
    paths=np.asarray(paths);obstacles=np.asarray(obstacles)
    with (out/"trajectory.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["step","time_s","agent","x_m","y_m"])
        for t,positions in enumerate(paths):
            for i,(x,y) in enumerate(positions):writer.writerow([t,t*cfg.dt,i+1,x,y])
    with (out/"obstacles.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["step","obstacle","x_m","y_m","radius_m"])
        for t,circles in enumerate(obstacles):
            for i,(x,y,r) in enumerate(circles):writer.writerow([t,i+1,x,y,r])
    metrics=dict(provenance="new evaluation; not original paper data",
                 checkpoint=str(checkpoint) if checkpoint else None,mode=mode,scenario=scenario,seed=seed,
                 duration_s=float(env.t*cfg.dt),env_steps=env.t,agent_steps=env.n*env.t,
                 success=info["success"],collision=info["collision"],return_sum=total,
                 mean_formation_error_m=float(np.mean(errors)),minimum_clearance_m=float(min(gaps)),
                 mean_final_goal_error_m=float(np.linalg.norm(env.p-env.goals,axis=1).mean()))
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    fig,ax=plt.subplots(figsize=(7,6),layout="constrained")
    for i in range(env.n):
        color=f"C{i}"
        ax.plot(paths[:,i,0],paths[:,i,1],color=color,label=f"Agent {i+1}")
        ax.scatter(*paths[0,i],marker="o",color=color,s=20)
        ax.scatter(*env.goals[i],marker="x",color=color,s=45)
    for i,(x,y,r) in enumerate(env.initial_obstacles):
        ax.add_patch(Circle((x,y),r,facecolor="0.75",edgecolor="0.45",alpha=.7))
        if scenario=="static_dynamic" and i==len(env.initial_obstacles)-1:
            ax.plot(obstacles[:,i,0],obstacles[:,i,1],":",color="0.5")
            x,y,r=obstacles[-1,i];ax.add_patch(Circle((x,y),r,fill=False,edgecolor="0.3"))
    status="success" if info["success"] else "collision" if info["collision"] else "time limit"
    ax.set(title=f"{scenario.replace('_',' ').title()} · {mode} · {status}\nReference implementation / {'checkpoint' if checkpoint else 'untrained'} policy",
           xlabel="x [m]",ylabel="y [m]",aspect="equal")
    ax.grid(alpha=.25);ax.legend(fontsize=8);ax.autoscale_view()
    fig.savefig(out/"trajectory.png",dpi=160);plt.close(fig)
    print(json.dumps(metrics,indent=2))
    return metrics

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("pure","hybrid"),default="hybrid")
    p.add_argument("--scenario",choices=(*SCENARIOS,"all"),default="all")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--out",type=Path,default=Path("runs/evaluation"))
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--max-steps",type=int)
    a=p.parse_args()
    for name in SCENARIOS if a.scenario=="all" else [a.scenario]:
        evaluate(a.mode,name,a.seed,a.out/name,a.checkpoint,a.max_steps)
if __name__=="__main__": main()
