"""Endpoint work/precision of fixed-step ESDIRK-(8,4,3) and rational ASC closure.

Run with e.g. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python compare.py all .
All times are wall-clock and include grid/weight setup. Calibrations are separate.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import lapack, lu_factor, lu_solve
from threadpoolctl import threadpool_limits, threadpool_info

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pilot"))
from models import ReactionDiffusion, build_cases
from rational import RationalPlan, solve_rational

coefficients = json.loads((HERE / "tableau.json").read_text())
A = np.array(coefficients["A"], dtype=float)
B = np.array(coefficients["b"], dtype=float)
C = np.array(coefficients["c"], dtype=float)
DIAGONAL = A[-1, -1]
assert np.array_equal(B, A[-1]) and C[-1] == 1
assert np.all(A.diagonal()[1:] == DIAGONAL)
assert np.max(abs(A.sum(axis=1)-C)) < 1e-15
BUDGETS = (1e-5, 1e-8)
METHODS = ("rational", "esdirk")


def save(name, data):
    target = HERE / name
    tmp = target.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)


def make_solver(model, t, y, shift):
    if isinstance(model, ReactionDiffusion):
        off_diag = np.full(len(y)-1, -shift*model.off)
        diagonal = 1 + 2*shift*model.off - shift*model.react*(1-3*y*y)
        dl, d, du, du2, piv, flag = lapack.dgttrf(off_diag.copy(), diagonal, off_diag)
        if flag != 0:
            raise ValueError("Tridiagonal factorization failed")
        def solve(rhs):
            correction, info = lapack.dgttrs(dl, d, du, du2, piv, rhs)
            if info != 0:
                raise ValueError("Tridiagonal solve failed")
            return correction
        return solve
    mat = np.eye(len(y)) - shift*model.jac(t,y)
    if len(y) == 2:
        a,b = mat[0]; c,d = mat[1]
        determinant = a*d-b*c
        def solve2(rhs):
            p,q = rhs
            return np.array([d*p-b*q, a*q-c*p]) / determinant
        return solve2
    fact = lu_factor(mat,check_finite=False)
    return lambda rhs: lu_solve(fact,rhs,check_finite=False)


def integrate_esdirk(model, n):
    y = model.y0.copy()
    h = (model.T-model.t0)/n
    shift = h*DIAGONAL
    stages = np.empty((8,len(y)))
    stages[0] = model.f(model.t0,y)
    counts = Counter(steps=n,stage_solves=7*n,f=1,linear_solves=0,
                     factorizations=0,roundoff_stops=0,refreshes=0)
    for step in range(n):
        t = model.t0+step*h
        solver = make_solver(model,t,y,shift)
        counts["factorizations"] += 1
        for i in range(1,8):
            rhs = y+h*(A[i,:i] @ stages[:i])
            ti = t+h*C[i]
            guess = y+(h*C[i])*stages[0]
            iteration_solver = solver
            for iteration in range(20):
                f = model.f(ti,guess)
                counts["f"] += 1
                residual = guess-rhs-shift*f
                norm = np.max(np.abs(guess))
                if np.max(np.abs(residual)) <= 3e-15*(1+norm+np.max(np.abs(rhs))):
                    break
                if iteration in (4,10):
                    iteration_solver = make_solver(model,ti,guess,shift)
                    counts["factorizations"] += 1
                    counts["refreshes"] += 1
                correction = iteration_solver(residual)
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
    return y, dict(counts)


def reference(model):
    if model.name != "AllenCahn96":
        return model.exact(model.T), 0.
    cache = HERE.parent/"pilot"/"measurements"/(model.name+"_reference.npz")
    if cache.exists():
        with np.load(cache) as prior:
            return prior["ref"][-1], float(prior["gap"])
    def tight(tol):
        sol = solve_ivp(model.f,(model.t0,model.T),model.y0,method="Radau",
                        jac=model.jac,rtol=tol,atol=.03*tol)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.y[:,-1]
    ref = tight(3e-13)
    return ref,float(np.max(np.abs(ref-tight(3e-12))))


def trajectory(model,method,n):
    t0 = time.perf_counter()
    if method == "esdirk":
        y, counts = integrate_esdirk(model,n)
    else:
        plan = RationalPlan(model,n,model.t0,model.T,[model.T])
        values, counts = solve_rational(plan,model.y0)
        y = values[0]
    return y, counts, time.perf_counter()-t0


class NonlinearCheck:
    t0,T = 0.,1.
    y0 = np.array([1.])
    def f(self,t,y):
        return -y*y
    def jac(self,t,y):
        return np.array([[-2*y[0]]])


def validate():
    m = NonlinearCheck()
    ns = [4,8,16,32,64]
    errors = [float(abs(integrate_esdirk(m,n)[0][0]-.5)) for n in ns]
    orders = np.log2(np.array(errors[:-1])/errors[1:])
    assert orders[-1] > 3.85 and orders[-1] < 4.15
    return dict(N=ns,errors=errors,orders=orders.tolist(),equation="y'=-y^2, y(0)=1")


def calibrate(cases, refs):
    history, pairs = [], []
    for model in cases:
        errors = {method:{} for method in METHODS}
        def trial(method,n):
            cache = errors[method]
            if n not in cache:
                try:
                    val, counts, _ = trajectory(model,method,n)
                    error = float(np.max(np.abs(val-refs[model.name])))
                    if not np.isfinite(error):
                        raise RuntimeError("nonfinite endpoint")
                except RuntimeError as exc:
                    history.append(dict(case=model.name,method=method,n=n,failure=str(exc)))
                    cache[n] = float("inf")
                else:
                    history.append(dict(case=model.name,method=method,n=n,error=error,counts=counts))
                    cache[n] = error
            return cache[n]

        for budget in BUDGETS:
            def bracket(method,target):
                hi = 1
                while trial(method,hi) > target:
                    hi *= 2
                    if hi > 2048:
                        raise RuntimeError("calibration limit")
                lo = hi//2
                while hi-lo>1:
                    mid = (hi+lo)//2
                    if trial(method,mid)>target:
                        lo = mid
                    else:
                        hi = mid
                return hi

            base = {m:bracket(m,budget) for m in METHODS}
            anchor = min(trial(m,n) for m,n in base.items())
            for m in METHODS:
                n = bracket(m,anchor*1.001)
                for neighbor in {max(1,n-1),n+1}:
                    trial(m,neighbor)
            choices = []
            for nr,er in errors["rational"].items():
                for ne,ee in errors["esdirk"].items():
                    if max(er,ee) > budget:
                        continue
                    ratio = max(er,ee)/min(er,ee)
                    # Minimize relative mismatch above 1.40, then prefer the
                    # fewest relative steps among all pairs inside this band.
                    score = (max(ratio/1.40,1), nr/base["rational"]+ne/base["esdirk"], ratio)
                    choices.append((score,nr,ne,er,ee))
            _,nr,ne,er,ee = min(choices)
            pairs.append(dict(case=model.name,target=budget,rational_n=nr,esdirk_n=ne,
                              rational_error=er,esdirk_error=ee,ratio=max(ee,er)/min(ee,er)))
            print(pairs[-1],flush=True)
            save("pairs.json",pairs)
            save("calibration.json",history)
    return pairs


def measure(maps, refs, pairs, repeats):
    jobs = [(p["case"],p["target"],m,p[m+"_n"],p[m+"_error"]) for p in pairs for m in METHODS]
    for name,_,m,n,_ in jobs:
        trajectory(maps[name],m,n)
    rng = random.Random(20261118)
    rows = []
    for rep in range(repeats):
        rng.shuffle(jobs)
        for name,target,m,n,expected in jobs:
            val, counts, elapsed = trajectory(maps[name],m,n)
            error = float(np.max(np.abs(val-refs[name])))
            assert np.isclose(error,expected,rtol=1e-6,atol=2e-14)
            rows.append(dict(case=name,target=target,method=m,n=n,error=error,counts=counts,
                             seconds=elapsed,rep=rep))
        save("timings.json",rows)
    summary = []
    for p in pairs:
        item = p.copy()
        for m in METHODS:
            group = [r for r in rows if (r['case'],r['target'],r['method'])==(p['case'],p['target'],m)]
            item[m+'_q25_med_q75_ms'] = np.percentile([1000*r['seconds'] for r in group],[25,50,75]).tolist()
            item[m+'_counts'] = group[0]['counts']
        item["esdirk_over_rational_time"] = item["esdirk_q25_med_q75_ms"][1]/item["rational_q25_med_q75_ms"][1]
        summary.append(item)
    save("summary.json",summary)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["all","calibrate","measure"])
    parser.add_argument("--repeats",type=int,default=7)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        cases = build_cases()
        maps = {m.name:m for m in cases}
        reference_results = {m.name:reference(m) for m in cases}
        refs = {name:v[0] for name,v in reference_results.items()}
        save("validation.json",dict(nonlinear=validate(),reference_gaps={name:v[1] for name,v in reference_results.items()},
                                   numpy=np.__version__,sys=sys.version,threadpools=threadpool_info()))
        if args.phase != "measure":
            pairs = calibrate(cases, refs)
            if args.phase=="calibrate":
                return
        else:
            pairs=json.loads((HERE/"pairs.json").read_text())
        measure(maps,refs,pairs,args.repeats)


if __name__ == "__main__":
    main()
