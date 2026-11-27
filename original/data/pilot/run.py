"""Calibrate both implementations by measured trajectory error, then time in serial.

The rational solver uses uniform steps with N calibrated against the reference;
Radau uses its internal adaptive controller. Setup for the rational plan is
included in each primary time, and isolated for the amortized timings.
"""
import argparse, json, os, platform, sys, time, random
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
import scipy
from threadpoolctl import threadpool_limits, threadpool_info
from models import build_cases

ROOT = Path(__file__).resolve().parent
from rational import RationalPlan, solve_rational, METHOD_CONSTANTS_SECONDS

GRID0 = np.unique(np.r_[np.linspace(0,1,1001),np.geomspace(1e-7,1.,251)])
GRID = np.sort(np.r_[GRID0, (GRID0[:-1]+GRID0[1:])/2])
COARSE_INDEX = np.searchsorted(GRID,GRID0)
BUDGETS = (1e-5,1e-8)
OUTPUT = ROOT / "measurements"


def save(name,data):
    OUTPUT.mkdir(exist_ok=True,parents=True)
    path = OUTPUT / name
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def radau(m,tol):
    sol=solve_ivp(m.f,(m.t0,m.T),m.y0,method="Radau",jac=m.jac,rtol=tol,atol=tol*.03,dense_output=True)
    if not sol.success: raise RuntimeError(sol.message)
    stats=dict(nfev=sol.nfev,njev=sol.njev,nlu=sol.nlu,accepted=len(sol.t)-1)
    return sol.sol(GRID).T, stats


def reference(m):
    if m.name != "AllenCahn96":
        return m.exact(GRID),0.
    v,_=radau(m,3e-13)
    coarse,_=radau(m,3e-12)
    return v,float(np.max(np.abs(v-coarse)))


def norms(values,ref):
    err=np.abs(values-ref)
    e=float(np.max(err))
    coarse=float(np.max(err[COARSE_INDEX]))
    return dict(error=e,end_error=float(np.max(err[-1])),coarse_error=coarse,
                grid_relative_change=(e-coarse)/max(e,np.finfo(float).eps))


def run_config(m,method,x,ref):
    t0=time.perf_counter()
    if method=='rational':
        plan=RationalPlan(m,int(x),m.t0,m.T,GRID)
        t1=time.perf_counter()
        vals,stats=solve_rational(plan,m.y0)
    else:
        t1=t0
        vals,stats=radau(m,x)
    t2=time.perf_counter()
    return {**norms(vals,ref),'setup':t1-t0,'solve':t2-t1,'total':t2-t0,'stats':{k:float(v) for k,v in stats.items() if np.isscalar(v) and isinstance(v,(int,float,np.number))}}


def calibrate(cases,refs):
    cache={}; history=[]; pairs=[]
    def trial(m,method,x):
        key=(m.name,method,x)
        if key not in cache:
            try:
                val=run_config(m,method,x,refs[m.name])
            except RuntimeError as exc:
                history.append(dict(case=m.name,method=method,x=x,status='failed',reason=str(exc)))
                save('calibration.json',history)
                cache[key]=float('inf')
                return cache[key]
            cache[key]=val['error']
            history.append(dict(case=m.name,method=method,x=x,**val))
            print('calib',m.name,method,x,'E %.4g'%val['error'],flush=True)
            save('calibration.json',history)
        return cache[key]

    for m in cases:
        for budget in BUDGETS:
            # Find the smallest feasible N in the bracket sampled here.
            low,hi=0,2
            while trial(m,'rational',hi)>budget:
                low,hi=hi,hi*2
                if hi>2048:raise RuntimeError('N cap')
            if hi==2 and trial(m,'rational',1)<=budget:hi=1
            while hi-low>1:
                mid=(hi+low)//2
                if trial(m,'rational',mid)<=budget:hi=mid
                else:low=mid
            N=hi
            anchor=trial(m,'rational',N)
            # Match Radau's achieved error to this actually measured trajectory.
            trials={}
            tol=min(1e-2, max(1e-12, anchor*6.))
            for _ in range(11):
                e=trial(m,'radau',tol); trials[tol]=e
                if budget>=e and .72<e/anchor<1.40:break
                loosest_low=max((t for t,y in trials.items() if y<anchor),default=0.)
                tightest_high=min((t for t,y in trials.items() if y>=anchor),default=1.)
                if 0<loosest_low<tightest_high<1:
                    tol=(loosest_low*tightest_high)**.5
                else:
                    tol=tol*np.clip(.93*anchor/max(e,1e-18),.12,6.)
                if any(abs(np.log(tol/t))<.015 for t in trials):break
            feasible=[t for t,e in trials.items() if e<=budget]
            if not feasible:raise RuntimeError('missing feasible Radau point')
            selected=min(feasible,key=lambda t:abs(np.log(trials[t]/anchor)))
            paired=max(trials[selected],anchor)/min(trials[selected],anchor)
            pairs.append(dict(case=m.name,target=budget,N=N,rtol=float(selected),
                              matched_error_ratio=float(paired),reference_gap=0.))
            print('pair',pairs[-1],flush=True)
            save('pairs.json',pairs)
    return pairs


def summarize(samples):
    ps={}
    for row in samples:
        key=(row['case'],row['target'],row['method']);ps.setdefault(key,[]).append(row)
    rows=[]
    for (name,target,method),part in ps.items():
        first=part[0]
        assert all(p['error']==first['error'] and p['stats']==first['stats'] for p in part)
        rows.append(dict(case=name,target=target,method=method,x=first['x'],error=first['error'],end_error=first['end_error'],
                         grid_relative_change=first['grid_relative_change'], stats=first['stats'],
                         **{k:[float(t) for t in np.percentile([r[k] for r in part],[25,50,75])] for k in ('total','setup','solve')}))
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['calibrate','measure','all']);p.add_argument('--repeats',type=int,default=7);args=p.parse_args()
    with threadpool_limits(limits=1):
        cases=build_cases()
        refs={}; gaps={}
        for m in cases:
            path=OUTPUT/(m.name+'_reference.npz')
            if args.phase=='measure' and path.exists():
                with np.load(path) as d:refs[m.name]=d['ref'];gaps[m.name]=float(d['gap'])
            else:
                refs[m.name],gaps[m.name]=reference(m)
                OUTPUT.mkdir(exist_ok=True)
                np.savez_compressed(path,grid=GRID,ref=refs[m.name],gap=gaps[m.name])
        if args.phase!='measure':
            pairs=calibrate(cases,refs)
            for pair in pairs:pair['reference_gap']=gaps[pair['case']]
            save('pairs.json',pairs)
            if args.phase=='calibrate':return
        else:pairs=json.loads((OUTPUT/'pairs.json').read_text())
        specs=[(next(m for m in cases if m.name==a['case']),a['target'],method,a[key]) for a in pairs for method,key in [('rational','N'),('radau','rtol')]]
        for m,b,method,x in specs:run_config(m,method,x,refs[m.name])
        rng=random.Random(20261118);allrows=[]
        for i in range(args.repeats):
            rng.shuffle(specs)
            for m,b,method,x in specs:
                val=run_config(m,method,x,refs[m.name])
                allrows.append(dict(case=m.name,target=b,method=method,x=x,repeat=i,**val))
            print('timed repetitions',i+1,flush=True)
            save('timings.json',allrows)
        save('summary.json',summarize(allrows))
        save('environment.json',dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,machine=platform.platform(),affinity=sorted(os.sched_getaffinity(0)),threadpools=threadpool_info(),method_universal_constants_seconds=METHOD_CONSTANTS_SECONDS,common_grid=len(GRID),coarse_grid=len(GRID0),repeats=args.repeats,ref_gaps=gaps))
if __name__=='__main__':main()
