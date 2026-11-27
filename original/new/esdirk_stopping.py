"""Sensitivity of the published eight-stage comparator to its Newton tolerance.

The fixed meshes and error ceilings come from the original endpoint comparison.
An independent seven-repetition campaign compares original ASC with ESDIRK
at the archived and the relaxed tolerances on the same machine.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import random
import platform
import scipy
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits


def integrate(model, n, tolerance, rk):
    y = model.y0.copy()
    h = (model.T-model.t0)/n
    shift = h*rk.DIAGONAL
    stages = np.empty((8,len(y)))
    stages[0] = model.f(model.t0,y)
    counts = Counter(steps=n,stage_solves=7*n,f=1,linear_solves=0,
                     factorizations=0,roundoff_stops=0,refreshes=0)
    for step in range(n):
        t = model.t0+step*h
        solver = rk.make_solver(model,t,y,shift)
        counts["factorizations"] += 1
        for i in range(1,8):
            rhs = y+h*(rk.A[i,:i] @ stages[:i])
            ti = t+h*rk.C[i]
            guess = y+(h*rk.C[i])*stages[0]
            solve_stage = solver
            for k in range(20):
                f = model.f(ti,guess)
                counts["f"] += 1
                residual = guess-rhs-shift*f
                norm = np.max(np.abs(guess))
                if np.max(np.abs(residual)) <= tolerance*(1+norm+np.max(np.abs(rhs))):
                    break
                if k in (4,10):
                    solve_stage = rk.make_solver(model,ti,guess,shift)
                    counts["factorizations"] += 1
                    counts["refreshes"] += 1
                correction = solve_stage(residual)
                counts["linear_solves"] += 1
                guess -= correction
                if np.max(np.abs(correction)) <= 4*np.finfo(float).eps*(1+norm):
                    counts["roundoff_stops"] += 1
                    f = model.f(ti,guess)
                    counts["f"] += 1
                    break
            else:
                raise RuntimeError("ESDIRK stage failed to converge")
            stages[i] = f
        y = guess.copy()
        stages[0] = stages[-1]
    return y,dict(counts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=Path(__file__).with_suffix(".json"))
    args=parser.parse_args()
    sys.path.insert(0,str(args.data.resolve()/"esdirk"))
    import compare as rk
    pairs=json.loads((args.data/"esdirk"/"pairs.json").read_text())
    out=[]
    with threadpool_limits(1):
        models={m.name:m for m in rk.build_cases()}
        for pair in pairs:
            name=pair["case"]; model=models[name]; n=pair["esdirk_n"]; budget=pair["target"]
            h=(model.T-model.t0)/n
            ref,_=rk.reference(model)
            y_policy,st_policy=integrate(model,n,3e-15,rk)
            y_raw,st_raw=rk.integrate_esdirk(model,n)
            assert np.array_equal(y_raw,y_policy) and st_raw==st_policy
            relaxed=max(3e-15,0.001*h*budget)
            y,st=integrate(model,n,relaxed,rk)
            err=float(np.max(np.abs(y-ref)))
            ref_err=float(np.max(np.abs(y_raw-ref)))
            assert np.isclose(ref_err,pair['esdirk_error'],rtol=2e-5,atol=1e-14)
            out.append(dict(case=name,N=n,ceiling=budget,tolerance=relaxed,
                            err_relaxed=err,err_baseline=ref_err,field_counts_relaxed=st,
                            field_counts_baseline=st_raw,error_ratio=err/ref_err))
        jobs=[]; samples=[]
        for p,r in zip(pairs,out):
            for variant in ('four_sweeps','esdirk_baseline','esdirk_relaxed'):
                jobs.append((p,r,variant))
        rng=random.Random(20261122)
        for repetition in range(-1,7):
            rng.shuffle(jobs)
            for p,r,variant in jobs:
                model=models[p["case"]]
                tic=perf_counter()
                if variant=='four_sweeps':
                    plan=rk.RationalPlan(model,p["rational_n"],model.t0,model.T,[model.T])
                    values,_=rk.solve_rational(plan,model.y0)
                    endpoint=values[-1]
                else:
                    tolerance=3e-15 if variant=='esdirk_baseline' else r['tolerance']
                    endpoint,_=integrate(model,p["esdirk_n"],tolerance,rk)
                elapsed=perf_counter()-tic
                if repetition>=0:
                    samples.append(dict(case=p['case'],ceiling=p['target'],run=repetition,
                                        variant=variant,seconds=elapsed))
        for r in out:
            group=[s for s in samples if (s['case'],s['ceiling'])==(r['case'],r['ceiling'])]
            quartiles={v:np.percentile([1000*s['seconds'] for s in group if s['variant']==v],
                                      [25,50,75]).tolist()
                       for v in ('four_sweeps','esdirk_baseline','esdirk_relaxed')}
            r['time_ms_q1_median_q3']=quartiles
            r['median_ASC_over_relaxed_ESDIRK']=quartiles['four_sweeps'][1]/quartiles['esdirk_relaxed'][1]
    env=dict(python=sys.version,scipy=scipy.__version__,numpy=np.__version__,
             host=platform.platform(),threads=1,seed=20261122,warmups=1,repetitions=7)
    args.output.write_text(json.dumps(dict(pairs=out,raw_timings=samples,environment=env),indent=2)+"\n")
    for r in out:
        print(r['case'],r['ceiling'],r['error_ratio'],r['median_ASC_over_relaxed_ESDIRK'],
              r['time_ms_q1_median_q3'])


if __name__ == "__main__":
    main()
