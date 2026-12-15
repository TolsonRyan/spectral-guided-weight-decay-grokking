"""Same full-batch computation for every arm. No final-test evaluation."""
import csv
import math
import sys
from time import perf_counter
from .design import ROOT,check,entries,load,sha,once,now
from .schedule import Policy,State,set_group
from train import environment,measure
from model import AdditionTransformer,batch,events,loss,partitions
import numpy as np
import torch


def train_one(folder,c):
    folder.mkdir(parents=True,exist_ok=False)
    torch.cuda.empty_cache()
    env=environment()
    torch.manual_seed(c["seed"])
    ids=partitions(c)
    once(folder/"config.json",c)
    once(folder/"split.json",ids)
    env["split_sha256"]=sha(folder/"split.json")
    net=AdditionTransformer(c).cuda()
    env["parameters"]=sum(p.numel() for p in net.parameters())
    assert env["parameters"]==226816
    once(folder/"environment.json",env)
    data,val=[batch(ids[k],113,"cuda") for k in ("train","validation")]
    policy=Policy(c["arm"],c["time_step"])
    opt=torch.optim.AdamW(net.parameters(),lr=c["lr"],betas=tuple(c["betas"]),
                          eps=c["eps"],weight_decay=policy.wd(1),fused=True)
    rows,specs=[],[]
    updates=np.empty((c["steps"],4),dtype=np.float64)
    lr=decay=wd=diag=save_seconds=0.
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=perf_counter()
    with (folder/"metrics.csv").open("x",newline="") as f:
        for step in range(c["steps"]+1):
            if step:
                lr=c["lr"]*min((step-1)/c["warmup"],1.)
                wd=policy.wd(step)
                set_group(opt,lr,wd)
                opt.zero_grad(set_to_none=True)
                loss(net(data[0]),data[1]).backward()
                opt.step()
                decay-=math.log1p(-lr*wd)
                updates[step-1]=(lr,wd,decay,math.exp(-decay))
            if step%c["eval_every"]:
                continue
            torch.cuda.synchronize()
            stamp=perf_counter()
            row,spec=measure(net,data,val,step,lr,decay)
            policy.observe(step,State(row["train_acc"],row["norm"],row["map_top5"]))
            torch.cuda.synchronize()
            dt=perf_counter()-stamp
            diag+=dt
            row.update(wd_used=wd,wd_next=policy.wd(step+1) if step<c["steps"] else 0.,
                       triggered=int(policy.trigger is not None),P=math.exp(-decay),
                       diagnostic_s=dt,diagnostic_total_s=diag,seconds=perf_counter()-start)
            if not all(math.isfinite(v) for v in row.values()):
                raise FloatingPointError((folder,step))
            if not rows:
                writer=csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            rows.append(row)
            specs.append(spec)
            if step%c["save_every"]==0:
                stamp=perf_counter()
                state=dict(step=step,model=net.state_dict(),config=c,
                           split_sha256=env["split_sha256"],trigger=policy.trigger)
                if step==c["steps"]:
                    state["optimizer"]=opt.state_dict()
                torch.save(state,folder/f"step_{step:06d}.pt")
                save_seconds+=perf_counter()-stamp
    np.save(folder/"spectra.npy",np.stack(specs))
    np.save(folder/"updates.npy",updates)
    torch.cuda.synchronize()
    summary=dict(**events(rows,c),final=rows[-1],candidate=policy.candidate,
                 trigger=policy.trigger,seconds=perf_counter()-start,diagnostics_s=diag,
                 save_s=save_seconds,peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20,
                 peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,end_utc=now())
    once(folder/"summary.json",summary)
    print(folder,summary["trigger"],summary["generalization"],row["val_acc"],
          round(summary["seconds"],2),flush=True)


def main(stage):
    assert stage in ("dev","confirm")
    lock=load(ROOT/("development_lock.json" if stage=="dev" else "confirmation_lock.json"))
    check(lock["sources"])
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    for folder,c in entries(stage):
        if (folder/"summary.json").exists():
            assert load(folder/"config.json")==c
            continue
        train_one(folder,c)


if __name__=="__main__":
    main(sys.argv[1])
