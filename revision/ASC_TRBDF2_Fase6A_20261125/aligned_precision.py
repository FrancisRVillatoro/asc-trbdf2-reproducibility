#!/usr/bin/env python3
"""Supplementary target-aligned comparison: use actual matched accuracy ceiling in Newton tolerance.
The ceiling is fixed offline from the archived ASC error, before any timings.
"""
import argparse,json,os,random,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from run_phase6a import POL,MATCH

def main():
 p=argparse.ArgumentParser();p.add_argument('--supplement',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('results'));p.add_argument('--repeats',type=int,default=11);args=p.parse_args();root=args.supplement.resolve();out=args.output
 fixed=json.loads((out/'fixed_sensitivity.json').read_text());sys.path[:0]=[str(root/'data/esdirk'),str(root/'new')]
 if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 import compare as rk
 from esdirk_stopping import integrate
 def save(n,data):(out/(n+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
 with threadpool_limits(1):
  models={m.name:m for m in rk.build_cases()};refs={name:rk.reference(m)[0] for name,m in models.items()};vectors={};cal=[];chosen={};samples=[]
  def run(k):
   name,nominal,eps,pol,n=k;m=models[name]
   if pol=='ASC':
    v,c=rk.solve_rational(rk.RationalPlan(m,n,m.t0,m.T,[m.T]),m.y0);return v[0],c
   if pol=='strict':return rk.integrate_esdirk(m,n)
   return integrate(m,n,max(3e-15,POL[pol]*(m.T-m.t0)/n*eps),rk)
  def evaluate(k):
   row=dict(key=list(k))
   try:
    v,c=run(k)
    if not np.isfinite(v).all():raise RuntimeError('nonfinite endpoint')
    row.update(error=float(np.max(abs(v-refs[k[0]]))),counts=c);vectors[k]=v
   except (RuntimeError,ValueError,FloatingPointError,OverflowError) as ex:row.update(error=None,failure=str(ex))
   cal.append(row);return row
  for f in fixed:
   name,nominal=f['case'],f['target'];ea=f['ASC']['error'];eps=min(nominal,MATCH*ea);ka=(name,nominal,eps,'ASC',f['ASC']['key'][-1]);chosen[ka]=evaluate(ka)
   for pol in POL:
    cap=max(64,4*max(f['ASC']['key'][-1],f['strict']['key'][-1])+16)
    for n in range(1,cap+1):
     k=(name,nominal,eps,pol,n);r=evaluate(k)
     if r['error'] is not None and r['error']<=eps:chosen[k]=r;break
    else:raise RuntimeError(f'No target-aligned match {name,nominal,pol}')
  save('aligned_calibration',cal)
  jobs=sorted(chosen);rng=random.Random(20261126)
  for rep in range(-1,args.repeats):
   rng.shuffle(jobs)
   for k in jobs:
    t=time.perf_counter_ns();v,c=run(k);ns=time.perf_counter_ns()-t
    assert np.array_equal(v,vectors[k]) and c==chosen[k]['counts']
    if rep>=0:samples.append(dict(key=list(k),rep=rep,ns=ns,error=chosen[k]['error'],counts=c))
  save('aligned_raw_timings',samples)
  ts={k:{s['rep']:s['ns'] for s in samples if tuple(s['key'])==k} for k in jobs};summary=[]
  for k,row in chosen.items():
   ka=next(z for z in chosen if z[:3]==k[:3] and z[3]=='ASC');q=np.percentile(np.array(list(ts[k].values()))/1e6,[25,50,75]).tolist();qa=np.median(list(ts[ka].values()))/1e6
   summary.append(dict(case=k[0],target=k[1],effective_ceiling=k[2],policy=k[3],n=k[4],error=row['error'],error_over_ASC=row['error']/chosen[ka]['error'],counts=row['counts'],ms_q25_med_q75=q,time_over_ASC=q[1]/qa,paired_time_over_ASC_q25_med_q75=np.percentile([ts[k][i]/ts[ka][i] for i in ts[k]],[25,50,75]).tolist()))
  save('aligned_summary',summary);print('DONE',len(cal),'calibrations',len(chosen),'timed configurations',len(samples),'timed runs')
  for r in summary:print(r['case'],r['target'],r['policy'],r['n'],f"err {r['error']:.3g} ratio {r['error_over_ASC']:.2f} ms {r['ms_q25_med_q75'][1]:.3f} speedup {r['time_over_ASC']:.2f}")
if __name__=='__main__':main()
