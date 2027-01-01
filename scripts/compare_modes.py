"""Run both modes with matched seeds and summarize newly computed evaluation metrics."""
import argparse,csv
from pathlib import Path
from vfh_ppo.train import train
from vfh_ppo.evaluate import evaluate
from vfh_ppo.env import SCENARIOS
from vfh_ppo.config import Config

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=25600)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,43,44])
    p.add_argument("--out",type=Path,default=Path("runs/comparison"))
    a=p.parse_args()
    rows=[]
    for seed in a.seeds:
        for mode in ("pure","hybrid"):
            root=a.out/f"seed_{seed}"/mode
            train(mode,"static_dynamic",a.steps,seed,root,Config())
            for s in SCENARIOS:
                rows.append(evaluate(mode,s,seed,root/"evaluation"/s,root/"policy.npz"))
    with (a.out/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

if __name__=="__main__": main()
