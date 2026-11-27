"""Match Radau to the already achieved (reference-free selection) ASC errors.

python adaptive_match.py
"""
from collections import defaultdict
import json
import random

import numpy as np
from threadpoolctl import threadpool_limits
from adaptive import controlled, radau_abs, timed
from models import build_cases
from run import OUTPUT, GRID, save


def select_radau(case, anchor, initial, ref):
    history = {}
    atol = initial
    for _ in range(18):
        if atol in history:
            break
        row, _ = timed(case, radau_abs, atol, ref)
        error = row['error']
        history[atol] = error
        if .85 < error/anchor < 1.18:
            break
        below = [t for t, e in history.items() if e < anchor]
        above = [t for t, e in history.items() if e > anchor]
        brackets = [(b, a) for b in below for a in above if b < a]
        if brackets:
            lo, hi = min(brackets, key=lambda z: z[1]/z[0])
            atol = (lo*hi)**.5
        else:
            atol *= np.clip(anchor/error, .075, 12.)
    best = min(history, key=lambda t: abs(np.log(history[t]/anchor)))
    return float(best), [(float(t), e) for t,e in history.items()]


def main():
    cases = {case.name: case for case in build_cases()}
    prior = json.loads((OUTPUT / 'adaptive_summary.json').read_text())
    refs = {}
    for name in cases:
        with np.load(OUTPUT / (name + '_reference.npz')) as data:
            assert np.array_equal(data['grid'], GRID)
            refs[name] = data['ref']

    configs = []
    pairs = []
    for row in prior:
        if row['method'] != 'controlled':
            continue
        m, itol, anchor = cases[row['case']], row['atol'], row['error']
        same = next(p for p in prior if p['method']=='radau_abs' and
                    (p['case'],p['atol'])==(m.name,itol))
        # Only Radau is tuned to the observed ASC accuracy.
        init = itol * anchor / same['error']
        chosen, history = select_radau(m, anchor, init, refs[m.name])
        error = dict(history)[chosen]
        ratio = max(anchor,error)/min(anchor,error)
        pairs.append(dict(case=m.name, ASC_Itol=itol, ASC_error=anchor,
                          Radau_atol=chosen, Radau_error=error, error_factor=ratio,
                          radau_calibration=history))
        print('pair', m.name, itol, 'error factor', ratio, flush=True)
        configs.extend([(m, itol, controlled, itol), (m, itol, radau_abs, chosen)])
    save('adaptive_match_pairs.json', pairs)
    for m, _, method, tol in configs:
        timed(m, method, tol, refs[m.name])

    rng = random.Random(182611)
    rows = []
    for rep in range(5):
        rng.shuffle(configs)
        for m, itol, method, tol in configs:
            row, _ = timed(m, method, tol, refs[m.name])
            rows.append(dict(repetition=rep, ASC_Itol=itol, **row))
        print('matched repetitions', rep+1, flush=True)
        save('adaptive_match_timings.json', rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row['case'], row['ASC_Itol'], row['method']].append(row)
    for pair in pairs:
        for label in ('controlled', 'radau_abs'):
            group = groups[pair['case'], pair['ASC_Itol'], label]
            assert all(r['error'] == group[0]['error'] and r['work']==group[0]['work'] for r in group)
            target = pair['ASC_error'] if label=='controlled' else pair['Radau_error']
            assert group[0]['error'] == target
            pair[label+'_Q1_med_Q3_ms'] = np.percentile([1000*r['total'] for r in group], [25,50,75]).tolist()
            pair[label+'_work'] = group[0]['work']
        pair['time_ratio_ASC_over_Radau'] = pair['controlled_Q1_med_Q3_ms'][1]/pair['radau_abs_Q1_med_Q3_ms'][1]
        print('conclusion', pair['case'], pair['ASC_Itol'], pair['time_ratio_ASC_over_Radau'], flush=True)
    save('adaptive_match_summary.json', pairs)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
