"""Generate replacement LaTeX table, detailed CSV, and supplementary SVG from raw summaries."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument('--supplement',type=Path,required=True);args=p.parse_args();root=args.supplement.resolve();out=Path('results');read=lambda n:json.loads((out/(n+'.json')).read_text())
 rows=read('summary');aligned=read('aligned_summary');fixed=read('fixed_sensitivity');policies=['strict','a0.001','a0.01','a0.1','a1'];cases=['coupled','RD32','RD128','AllenCahn96'];labels=['Coupled ODE','RD32','RD128','Allen--Cahn96'];goals=[1e-5,1e-8]
 allrows=[dict(r) for r in rows]+[dict(r,protocol='target_aligned') for r in aligned]
 with open(out/'comparison.csv','w',newline='') as f:
  fields=['protocol','case','target','effective_ceiling','policy','n','error','error_over_ASC','match_status','q25_ms','median_ms','q75_ms','time_over_ASC','paired_ratio_q25','paired_ratio_median','paired_ratio_q75','f','g','linear_solves','factorizations_or_jacobian','newton_iterations','stage_solves']
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for r in allrows:
   q=r['ms_q25_med_q75'];rq=r['paired_time_over_ASC_q25_med_q75'];c=r['counts'];d={k:r.get(k) for k in fields};d.update(q25_ms=q[0],median_ms=q[1],q75_ms=q[2],paired_ratio_q25=rq[0],paired_ratio_median=rq[1],paired_ratio_q75=rq[2],f=c.get('f'),g=c.get('g'),linear_solves=c.get('linear_solves'),factorizations_or_jacobian=c.get('factorizations',c.get('jacobian')),newton_iterations=c.get('newton_iterations',c.get('linear_solves')),stage_solves=c.get('stage_solves'));w.writerow(d)
 lookup={(r['case'],r['target'],r['policy']):r for r in aligned}
 # Preserve unchanged Radau, History and local-J entries from original raw timings.
 sys.path.insert(0,str(root/'new'));import figures
 campaigns=figures.read_campaigns(root/'data')
 table=[r'\begin{tabular}{llrrrrr}\toprule',r'System & Setting & Radau$^{f}$ & Radau$^{a}$ & ESDIRK$^{\dagger}$ & History & Local $J$ \\',r'\midrule']
 for case,label in zip(cases,labels):
  for goal in goals:
   cells=[label if goal==goals[0] else '', 'loose' if goal==goals[0] else 'tight']
   for i,(group,primary,comparator) in enumerate(campaigns):
    if i==2:cells.append(f"{1/lookup[case,goal,'a1']['time_over_ASC']:.2f}")
    elif (case,goal,primary) in group:cells.append(f'{group[case,goal,primary][2]/group[case,goal,comparator][2]:.2f}')
    else:cells.append('--')
   table.append(' & '.join(cells)+r' \\')
 table.append(r'\bottomrule\end{tabular}');Path('time_comparison.tex').write_text('\n'.join(table)+'\n')
 # Eight target-aligned pairs; IQR for per-run ESDIRK/ASC ratio.
 plt.rcParams.update({'font.size':9,'svg.fonttype':'none'});fig,ax=plt.subplots(figsize=(8.4,4.3),layout='constrained');x=np.arange(8);labels2=[f'{lab.replace("--","–")}\n{g:.0e}' for lab in labels for g in goals]
 for offset,pol,m,label in [(-.22,'strict','o','Strict'),(0,'a0.01','s',r'$\alpha=10^{-2}$'),(.22,'a1','D',r'$\alpha=1$')]:
  q=np.array([lookup[c,g,pol]['paired_time_over_ASC_q25_med_q75'] for c in cases for g in goals]);ax.errorbar(x+offset,q[:,1],yerr=[q[:,1]-q[:,0],q[:,2]-q[:,1]],fmt=m,capsize=3,label=label,ms=5,lw=1)
 ax.axhline(1,ls='--',lw=1,color='.4');ax.set_xticks(x,labels2,fontsize=8);ax.set_ylabel('Paired elapsed-time ratio (ESDIRK / ASC)');ax.set_ylim(0);ax.grid(axis='y',alpha=.25);ax.legend(frameon=False,ncol=3,loc='upper right');ax.spines[['top','right']].set_visible(False);fig.savefig('esdirk_target_aligned.svg');plt.close(fig)
 # concise self-contained main-text replacement table note in English
 Path('revision_section_6_4.tex').write_text(r'''% Proposed replacement prose for Sec. 6.4; adapt labels to the master manuscript.
For the endpoint comparison, the simplified Newton iteration is stopped when
$\|r_i\|_\infty\le\max(3\times10^{-15},\alpha h\varepsilon_*)
(1+\|Y_i\|_\infty+\|b_i\|_\infty)$, with the same Jacobian reuse and roundoff safeguards as in the original implementation. The original fixed-mesh sensitivity test with $\alpha=10^{-2}$ changes the endpoint error norm by at most $1.8\%$ relative to the strict solve, although the endpoint vector perturbation can reach $24\%$ of the strict discretization error. We therefore also recalibrated all ESDIRK meshes against the common accuracy ceiling $\varepsilon_*=\min(\varepsilon,1.4e_{\mathrm{ASC}})$ fixed offline from the archived ASC endpoint error. This is a work--precision experiment, not an a priori error controller. With the single, deliberately relaxed policy $\alpha=1$, ESDIRK meets all eight ceilings; its original step counts are recovered. The median ESDIRK/ASC time ratios in the four reaction--diffusion configurations are $1.77$--$2.21$, and the tight coupled case gives $2.51$. The loose coupled case is near parity (the paired interquartile range crosses one), while ESDIRK is faster in both Allen--Cahn cases (ratios $0.58$ and $0.74$). Thus the observed advantage is problem- and accuracy-dependent rather than general. Timings are from eleven randomized repetitions with one warmup per configuration, including per-mesh setup and excluding reference-based calibration and one-time universal coefficient generation. All residual tolerances, work counters, failures and raw timings are supplied in the supplement.

% Suggested caption addition to Table 2 (table entries ASC/comparator):
% $\dagger$ ESDIRK: new paired endpoint-only timings with the common target-aligned
% ceiling and $\alpha=1$; other columns retain their original paired protocols.
''')
if __name__=='__main__':main()
