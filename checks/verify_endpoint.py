import sys,json,pathlib, numpy as np
from threadpoolctl import threadpool_limits
root=pathlib.Path(sys.argv[1]).resolve()
phase=root/'revision/ASC_TRBDF2_Fase6A_20261125/results'
sys.path[:0]=[str(root/'original/data/esdirk'),str(root/'original/new')]
import compare as rk
from esdirk_stopping import integrate
summary=json.loads((phase/'aligned_summary.json').read_text())
raw=json.loads((phase/'raw_timings.json').read_text()); aligned=json.loads((phase/'aligned_raw_timings.json').read_text())
print('policy names:',sorted(set(x['policy'] for x in summary)))
with threadpool_limits(1):
 models={m.name:m for m in rk.build_cases()}; refs={k:rk.reference(m)[0] for k,m in models.items()}; out=[]
 for row in summary:
  k=row['case']; m=models[k]; n=row['n']; p=row['policy']; eps=row['effective_ceiling']
  if p=='ASC':
   v,c=rk.solve_rational(rk.RationalPlan(m,n,m.t0,m.T,[m.T]),m.y0); v=v[0]
  elif p=='strict':v,c=rk.integrate_esdirk(m,n)
  else:
   a=float(p[1:])
   v,c=integrate(m,n,max(3e-15,a*(m.T-m.t0)/n*eps),rk)
  e=float(np.max(abs(v-refs[k]))); out.append(dict(case=k,target=row['target'],policy=p,n=n,archived_error=row['error'],reproduced_error=e,error_equal=e==row['error'],counts_equal=c==row['counts'],within_ceiling=e<=eps))
print('rows',len(out),'errors equal',sum(r['error_equal'] for r in out),'counts equal',sum(r['counts_equal'] for r in out),'within ceilings',sum(r['within_ceiling'] for r in out)); print([r for r in out if not(r['error_equal'] and r['counts_equal'])][:5]); pathlib.Path(sys.argv[2] if len(sys.argv)>2 else 'endpoint_replay.json').write_text(json.dumps(out,indent=2)+'\n')
