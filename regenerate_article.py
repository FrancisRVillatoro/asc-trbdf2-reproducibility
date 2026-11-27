#!/usr/bin/env python3
"""Regenerate final manuscript tables and work-precision figure from archived timings.
All ratios are calculated from within-campaign medians. No benchmark is rerun.
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--paper',type=Path,required=True); args=parser.parse_args()
    dest=args.paper.resolve(); sections=dest/'sections'; figures=dest/'figures'; sections.mkdir(parents=True,exist_ok=True);figures.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(ROOT/'original'/'new')); import figures as f
    campaigns=f.read_campaigns(ROOT/'original'/'data'); f.write_order_table(ROOT/'original'/'data',sections);f.plot(campaigns,figures)
    path=next((ROOT/'revision').glob('ASC_TRBDF2_Fase6A_*'))/'results'
    data=json.loads((path/'aligned_raw_timings.json').read_text()); summary=json.loads((path/'aligned_summary.json').read_text()); groups=defaultdict(list)
    for r in data:groups[tuple(r['key'])].append(r)
    assert len(data)==528 and len(groups)==48
    summaries={(x['case'],x['target'],x['effective_ceiling'],x['policy'],x['n']):x for x in summary}
    assert set(groups)==set(summaries)
    lookup={}; checks=[]
    for key,rows in groups.items():
        case,goal,ceiling,policy,n=key; s=summaries[key]; assert len(rows)==11 and sorted(r['rep'] for r in rows)==list(range(11));assert all(r['error']==s['error'] and r['counts']==s['counts'] for r in rows)
        assert all(r['error']<=ceiling for r in rows)
        quant=np.percentile([r['ns']/1e6 for r in rows],[25,50,75]); assert np.allclose(quant,s['ms_q25_med_q75'],rtol=1e-12,atol=1e-12)
        lookup[case,goal,policy]=(s,quant[1]);checks.append({'case':case,'target':goal,'policy':policy,'median_ms':float(quant[1]),'error':s['error']})
    out=[r'\begin{tabular}{llrrrr|r}\toprule',r' & & \multicolumn{4}{c}{Trajectory error} & Terminal error \\',r'\cmidrule(lr){3-6}\cmidrule(lr){7-7}',r'System & Setting & Radau$^{f}$ & Radau$^{a}$ & History & Local $J$ & ESDIRK$^{\dagger}$ \\',r'\midrule']
    pairs=[]
    for label,case in zip(f.TEX_NAMES,f.CASES):
        for goal in f.GOALS:
            cells=[label if goal==f.GOALS[0] else '', 'loose' if goal==f.GOALS[0] else 'tight']
            for i in [0,1,3,4]:
                group,primary,comparator=campaigns[i]; cells.append(f'{group[case,goal,primary][2]/group[case,goal,comparator][2]:.2f}' if (case,goal,primary) in group else '--')
            sa,ta=lookup[case,goal,'ASC']; se,te=lookup[case,goal,'a1']; assert np.isclose(te/ta,se['time_over_ASC'],rtol=1e-12)
            cells.append(f'{ta/te:.2f}');out.append(' & '.join(cells)+r' \\')
            pairs.append({'case':case,'target':goal,'ceiling':se['effective_ceiling'],'asc_steps':sa['n'],'esdirk_steps':se['n'],'asc_error':sa['error'],'esdirk_error':se['error'],'asc_ms':float(ta),'esdirk_ms':float(te),'asc_over_esdirk':float(ta/te),'esdirk_over_asc':float(te/ta)})
    out.append(r'\bottomrule\end{tabular}');(sections/'time_comparison.tex').write_text('\n'.join(out)+'\n');(dest/'regeneration_checks.json').write_text(json.dumps({'aligned_raw_records':len(data),'aligned_configurations':len(groups),'all_ceilings_and_counters_verified':True,'pairs':pairs,'all_configurations':checks},indent=2)+'\n')
    print('Regenerated 2 tables and 1 figure; verified 528 aligned raw measurements in 48 configurations and eight updated pairs.')
if __name__=='__main__':main()
