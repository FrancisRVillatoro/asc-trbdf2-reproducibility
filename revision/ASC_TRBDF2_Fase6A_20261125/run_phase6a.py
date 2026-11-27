#!/usr/bin/env python3
"""Endpoint audit; exact/reference solution used offline only. Original solvers unchanged."""
import argparse, hashlib, json, os, platform, random, sys, time
from pathlib import Path
import numpy as np
import scipy
from threadpoolctl import threadpool_limits, threadpool_info
POL={'strict':None,'a0.001':.001,'a0.01':.01,'a0.1':.1,'a1':1.}
MATCH=1.4; THRESHOLD=.05; SEED=20261125

def main():
 p=argparse.ArgumentParser();p.add_argument('--supplement',type=Path,required=True);p.add_argument('--prior',type=Path);p.add_argument('--output',type=Path,default=Path('results'));p.add_argument('--repeats',type=int,default=11);p.add_argument('--no-pin',action='store_true');args=p.parse_args()
 root=args.supplement.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 def save(name,x):(out/(name+'.json')).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
 affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None
 if affinity and not args.no_pin:os.sched_setaffinity(0,{affinity[0]})
 sys.path[:0]=[str(root/'data/esdirk'),str(root/'new')]
 import compare as rk
 from esdirk_stopping import integrate
 from rational import METHOD_CONSTANTS_SECONDS
 pairs=json.loads((root/'data/esdirk/pairs.json').read_text());old={(r['case'],r['target'],r['factor']):r for r in json.loads(args.prior.read_text())} if args.prior else {}
 with threadpool_limits(1):
  models={m.name:m for m in rk.build_cases()};refs={k:rk.reference(m) for k,m in models.items()}
  save('environment',dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),None) if Path('/proc/cpuinfo').exists() else None,affinity_before=affinity,affinity=sorted(os.sched_getaffinity(0)) if affinity else None,threadpools=threadpool_info(),seed=SEED,repeats=args.repeats,warmups=1,reference_gaps={k:g for k,(_,g) in refs.items()},method_constants_seconds=METHOD_CONSTANTS_SECONDS,source_sha256={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [root/'data/esdirk/compare.py',root/'data/esdirk/pairs.json',root/'data/esdirk/tableau.json',root/'new/esdirk_stopping.py',root/'data/pilot/models.py',root/'data/pilot/rational.py',root/'data/pilot/measurements/AllenCahn96_reference.npz']}))
  cache={};vectors={}
  def run(k):
   name,eps,pol,n=k;m=models[name];h=(m.T-m.t0)/n
   if pol=='ASC':
    v,c=rk.solve_rational(rk.RationalPlan(m,n,m.t0,m.T,[m.T]),m.y0);return v[0],c
   if pol=='strict':return rk.integrate_esdirk(m,n)
   return integrate(m,n,max(3e-15,POL[pol]*h*eps),rk)
  def evalk(k):
   if k not in cache:
    row=dict(key=list(k));cache[k]=row
    try:
     v,c=run(k)
     if not np.isfinite(v).all():raise RuntimeError('nonfinite state')
     row.update(error=float(np.max(abs(v-refs[k[0]][0]))),counts=c);vectors[k]=v.copy()
    except (RuntimeError,ValueError,FloatingPointError,OverflowError) as ex:row.update(error=None,failure=str(ex))
   return cache[k]
  fixed=[];configs=set();protocols=[]
  def add(name,eps,proto,pol,k,status=None):
   assert evalk(k)['error'] is not None
   configs.add(k);protocols.append(dict(case=name,target=eps,protocol=proto,policy=pol,key=list(k),match_status=status))
  for pair in pairs:
   name,eps=pair['case'],pair['target'];ka=(name,eps,'ASC',pair['rational_n']);ks=(name,eps,'strict',pair['esdirk_n']);a=evalk(ka);s=evalk(ks)
   assert np.isclose(a['error'],pair['rational_error'],rtol=2e-5,atol=2e-14) and np.isclose(s['error'],pair['esdirk_error'],rtol=2e-5,atol=2e-14)
   v,c=integrate(models[name],ks[-1],3e-15,rk);assert np.array_equal(v,vectors[ks]) and c==s['counts']
   r=dict(case=name,target=eps,ASC=a,strict=s)
   for pol,alpha in POL.items():
    if alpha is None:continue
    k=(name,eps,pol,ks[-1]);d=evalk(k);q=dict(d,error_ratio=d['error']/s['error'],endpoint_change_relative=float(np.max(abs(vectors[k]-vectors[ks]))/s['error']),within_budget=d['error']<=eps)
    if old:
     prev=old[name,eps,alpha];q['review_error_abs_difference']=abs(d['error']-prev['error']);q['review_counts_equal']=d['counts']==prev['counts'];assert np.isclose(d['error'],prev['error'],rtol=2e-5,atol=2e-14) and q['review_counts_equal']
    r[pol]=q
   fixed.append(r);print('fixed',name,eps,[(pol,r[pol]['counts']['linear_solves'],round(r[pol]['error_ratio'],5),round(r[pol]['endpoint_change_relative'],5)) for pol in POL if pol!='strict'],flush=True)
  checks={pol:dict(alpha=alpha,max_abs_relative_error_change=max(abs(r[pol]['error_ratio']-1) for r in fixed),max_relative_endpoint_change=max(r[pol]['endpoint_change_relative'] for r in fixed),all_within_budget=all(r[pol]['within_budget'] for r in fixed)) for pol,alpha in POL.items() if alpha is not None}
  for q in checks.values():q['accepted']=q['all_within_budget'] and max(q['max_abs_relative_error_change'],q['max_relative_endpoint_change'])<=THRESHOLD
  accepted=[k for k in checks if checks[k]['accepted']];selected=max(accepted,key=lambda k:POL[k]) if accepted else 'strict'
  save('fixed_sensitivity',fixed);save('policy_selection',dict(criterion='largest common alpha: all ceilings met, relative error-norm and vector endpoint changes <= 5% of strict endpoint error on all eight archived meshes; no timing used',threshold=THRESHOLD,selected=selected,selected_terminal_norm=max((k for k in checks if checks[k]['all_within_budget'] and checks[k]['max_abs_relative_error_change']<=THRESHOLD),key=lambda k:POL[k],default='strict'),checks=checks));print('SELECTED',selected,checks,flush=True)
  # Common ceiling: first N. Matched: first N in 1.4 band around archived ASC error.
  for pair in pairs:
   name,eps=pair['case'],pair['target'];ka=(name,eps,'ASC',pair['rational_n']);ea=evalk(ka)['error'];cap=max(64,4*max(pair['rational_n'],pair['esdirk_n'])+16)
   add(name,eps,'fixed','ASC',ka);add(name,eps,'matched','ASC',ka,'anchor')
   for pol in ['ASC']+list(POL):
    if pol!='ASC':add(name,eps,'fixed',pol,(name,eps,pol,pair['esdirk_n']))
    budget=upper=match=None
    for n in range(1,cap+1):
     k=(name,eps,pol,n);e=evalk(k)['error']
     if e is None:continue
     if budget is None and e<=eps:budget=k
     if pol=='ASC':
      if budget:break
     else:
      if upper is None and e<=min(eps,MATCH*ea):upper=k
      if ea/MATCH<=e<=min(eps,MATCH*ea):match=k;break
    if budget is None:raise RuntimeError(f'No common budget {name,eps,pol}')
    add(name,eps,'budget',pol,budget,'first_n_meeting_ceiling')
    if pol!='ASC':
     if match:add(name,eps,'matched',pol,match,'two_sided')
     elif upper:add(name,eps,'matched',pol,upper,'one_sided_more_accurate')
     else:print('NO MATCH',name,eps,pol,'up to N',cap,flush=True)
   print('calibration',name,eps,[(r['protocol'],r['policy'],r['key'][-1],r['match_status']) for r in protocols if r['case']==name and r['target']==eps and r['protocol']!='fixed'],flush=True)
  save('calibration',list(cache.values()));save('protocols',protocols)
  jobs=sorted(configs);rng=random.Random(SEED);samples=[]
  for rep in range(-1,args.repeats):
   rng.shuffle(jobs)
   for k in jobs:
    tic=time.perf_counter_ns();v,c=run(k);ns=time.perf_counter_ns()-tic
    assert np.array_equal(v,vectors[k]) and c==cache[k]['counts']
    if rep>=0:samples.append(dict(key=list(k),rep=rep,ns=ns,error=cache[k]['error'],counts=c))
   print('timing block',rep,'configurations',len(jobs),flush=True)
   if rep>=0:save('raw_timings',samples)
  ts={k:{s['rep']:s['ns'] for s in samples if tuple(s['key'])==k} for k in jobs};summary=[]
  for r in protocols:
   k=tuple(r['key']);a=next(z for z in protocols if z['case']==r['case'] and z['target']==r['target'] and z['protocol']==r['protocol'] and z['policy']=='ASC');ka=tuple(a['key']);q=np.percentile(np.array(list(ts[k].values()))/1e6,[25,50,75]).tolist();qa=np.median(list(ts[ka].values()))/1e6
   summary.append(dict(**r,n=k[-1],error=cache[k]['error'],error_over_ASC=cache[k]['error']/cache[ka]['error'],counts=cache[k]['counts'],ms_q25_med_q75=q,time_over_ASC=q[1]/qa,paired_time_over_ASC_q25_med_q75=np.percentile([ts[k][i]/ts[ka][i] for i in ts[k]],[25,50,75]).tolist()))
  save('summary',summary);print('DONE',len(cache),'calibrations',len(jobs),'timed configurations',len(samples),'timed runs',flush=True)
if __name__=='__main__':main()
