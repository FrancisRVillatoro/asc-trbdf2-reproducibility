"""Calibrate seven-history comparator and time it alongside the original ASC."""
import argparse
import csv
import json
import random
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from threadpoolctl import threadpool_limits
from ap7 import HistoryPlan, solve
from run import GRID, OUTPUT, norms, RationalPlan, solve_rational
from models import build_cases

ROOT=Path(__file__).resolve().parent


def load(filename):
    return json.loads(filename.read_text())


def save(filename,data):
    filename.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def run_solver(m,N,ref,method):
    tic=perf_counter()
    if method=="AP7":
        plan=HistoryPlan(m,N,m.t0,m.T,GRID)
        init=perf_counter()
        values,stats,startup=solve(plan,m.y0)
    else:
        plan=RationalPlan(m,N,m.t0,m.T,GRID)
        init=perf_counter()
        values,stats=solve_rational(plan,m.y0)
        startup=0.
    end=perf_counter()
    if not np.isfinite(values).all():
        raise ValueError("nonfinite computed trajectory")
    return dict(**norms(values,ref),stats=stats,total=end-tic,setup=init-tic,solve=end-init,
                startup=startup,startup_share=startup/(end-tic))


def calibrate(models,refs):
    """Require at least one true history update, even when ASC needs N<=6."""
    baseline=[x for x in load(OUTPUT/"summary.json") if x["method"]=="rational"]
    pairs=[]
    trace=[]
    for m in models:
        memo={}
        def err(n,method="AP7"):
            k=(method,n)
            if k not in memo:
                try:
                    with np.errstate(over="ignore",invalid="ignore"):
                        e=run_solver(m,n,refs[m.name],method)["error"]
                except (ValueError,RuntimeError, FloatingPointError) as exc:
                    e=np.inf
                    failure=str(exc)
                memo[k]=e
                trace.append(dict(case=m.name,method=method,N=n,error=e if np.isfinite(e) else None,
                                  **({} if np.isfinite(e) else dict(failure=failure))))
            return memo[k]
        def ap_n_for(t):
            # Sample coarse grids even if the shortest history is already feasible,
            # to expose fragile one-step extrapolation and transient instability.
            for n in [7,8,9,10,12,14,16,20,24,32,48,64]:
                err(n)
            high=64
            while err(high)>t and high<4096:
                high*=2
            if err(high)>t:
                raise RuntimeError("No grid within the work cap")
            previous=7
            sampled=sorted(n for method,n in memo if method=="AP7")
            for n in sampled:
                if err(n)<=t:
                    if n!=7:
                        lo,hi=previous,n
                        while hi-lo>1:
                            mid=(lo+hi)//2
                            if err(mid)>t:
                                lo=mid
                            else:
                                hi=mid
                    break
                previous=n
            possible=[(abs(np.log(e/t)),n) for (method,n),e in memo.items()
                      if method=="AP7" and 0<e<=t]
            return min(possible)[1]
        for b in sorted([b for b in baseline if b["case"]==m.name],key=lambda item:-item["target"]):
            # Pair AP7 with this achieved ASC error, accepting measurements that
            # are up to 25% above the anchor provided the stated budget is met.
            cap=min(b["target"],1.25*b["error"])
            ap_n_for(cap)
            threshold=b["error"]
            feasible=[(abs(np.log(e/threshold)),n) for (method,n),e in memo.items()
                      if method=="AP7" and 0<e<=cap]
            apn=min(feasible)[1]
            ape=err(apn)
            oldn=int(b["x"])
            # If a minimum of seven steps oversatisfies the budget, recalibrate
            # ASC to that achieved error and report this supplementary comparison.
            if max(ape/b["error"],b["error"]/ape)>1.5:
                hi=oldn
                while err(hi,"ASC")>ape and hi<2048:
                    hi*=2
                lo=oldn
                while hi-lo>1:
                    mid=(hi+lo)//2
                    if err(mid,"ASC")<=ape: hi=mid
                    else: lo=mid
                ascn=min([n for n in {oldn,lo,hi} if err(n,"ASC")<=b["target"]],
                         key=lambda n:abs(np.log(err(n,"ASC")/ape)))
            else:
                ascn=oldn
            asce=err(ascn,"ASC")
            pairs.append(dict(case=m.name,target=b["target"],AP7=apn,ASC=ascn,
                              ap_error=ape,asc_error=asce,pilot_asc_N=oldn,pilot_error=b["error"],
                              error_ratio=max(ape,asce)/min(ape,asce)))
            print(pairs[-1],flush=True)
        save(ROOT/"calibration.json",trace)
        save(ROOT/"pairs.json",pairs)
    return pairs


def timing(models,refs,pairs,repeats):
    byname={m.name:m for m in models}
    tasks=[(p["case"],p["target"],method,p[method]) for p in pairs for method in ["ASC","AP7"]]
    for case,target,method,n in tasks:
        run_solver(byname[case],n,refs[case],method)
    rng=random.Random(20261118)
    samples=[]
    for run in range(repeats):
        rng.shuffle(tasks)
        for case,target,method,n in tasks:
            detail=run_solver(byname[case],n,refs[case],method)
            samples.append(dict(case=case,target=target,method=method,N=n,repeat=run,**detail))
        save(ROOT/"timings.json",samples)
        print("repetition",run+1,flush=True)
    summary=[]
    for p in pairs:
        for method in ["AP7","ASC"]:
            sub=[r for r in samples if (r["case"],r["target"],r["method"])==
                 (p["case"],p["target"],method)]
            first=sub[0]
            assert all(r["error"]==first["error"] and r["stats"]==first["stats"] for r in sub)
            row=dict(case=p["case"],target=p["target"],method=method,N=p[method],error=first["error"],
                     end_error=first["end_error"],grid_relative_change=first["grid_relative_change"])
            for field in ["total","setup","solve","startup","startup_share"]:
                q=np.percentile([r[field] for r in sub],[25,50,75])
                for name,x in zip(["q25","median","q75"],q): row[field+"_"+name]=float(x)
            row.update(first["stats"])
            summary.append(row)
    save(ROOT/"summary.json",summary)
    with (ROOT/"summary.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=sorted({k for r in summary for k in r}))
        writer.writeheader()
        writer.writerows(summary)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("phase",choices=["calibrate","measure"])
    cli.add_argument("--repeats",type=int,default=7)
    args=cli.parse_args()
    models=build_cases()
    refs={}
    for m in models:
        with np.load(OUTPUT/(m.name+"_reference.npz")) as data:
            assert np.array_equal(data["grid"],GRID)
            refs[m.name]=data["ref"]
    with threadpool_limits(limits=1):
        if args.phase=="calibrate":
            calibrate(models,refs)
        else:
            timing(models,refs,load(ROOT/"pairs.json"),args.repeats)

if __name__=="__main__":
    main()
