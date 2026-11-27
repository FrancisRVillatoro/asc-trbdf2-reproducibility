"""Absolute, reference-free step selection for the rational four-sweep map.

python adaptive.py [--repeats 5]
Each accepted macrostep returns two fine steps without extrapolation. A reference
is used only after integration to assess the trajectory on the common grid.
"""
import argparse
from collections import Counter
import random
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits

from models import build_cases
from rational import RationalPlan, solve_rational, NODES, _lagrange
from run import GRID, OUTPUT, norms, save

ATOLS = (1.e-5, 1.e-8)
# Fine stage nodes cover both half-intervals. Only the endpoint supports the
# usual leading step-doubling proportionality with factor 2**6 - 1.
PROBE = np.linspace(0., 1., 13)


def observe(times, t, end, stages):
    h = end - t
    theta = np.clip((times - t) / h, 0., 1.)
    right = np.searchsorted(theta, .5, side='left')
    values = np.empty((len(theta), stages.shape[1]))
    for sl, local_theta, stage in (
        (slice(None, right), 2*theta[:right], stages[:7]),
        (slice(right, None), 2*theta[right:] - 1, stages[6:]),
    ):
        if len(local_theta):
            values[sl] = _lagrange(local_theta, NODES) @ stage
    return values


def controlled(model, atol):
    t, y = model.t0, model.y0.copy()
    h = (model.T - t)/8
    index = 0
    values = np.empty((len(GRID), len(y)))
    counts = Counter()
    records = []
    setup = 0.
    while t < model.T:
        end = min(model.T, t + h)
        step = end - t
        if step < 2e-14*(model.T - model.t0):
            raise RuntimeError('Minimum adaptive step reached')
        times = t + step*PROBE
        times[-1] = end
        before = perf_counter()
        coarse = RationalPlan(model, 1, t, end, times)
        fine = RationalPlan(model, 2, t, end, times)
        setup += perf_counter() - before
        # Failed nonlinear solves have their own rejection reason. The current
        # cases finish all Newton solves; work counters are exact for them.
        try:
            yc, work = solve_rational(coarse, y)
            counts.update(work)
            yf, work = solve_rational(fine, y)
            counts.update(work)
        except RuntimeError:
            counts['failed_nonlinear_attempts'] += 1
            records.append((t, step, False, None))
            h = .25*step
            continue
        difference = np.abs(yf - yc)
        indicator = max(np.max(difference[1:-1]), np.max(difference[-1])/63.)
        accepted = bool(indicator <= atol)
        records.append((t, step, accepted, float(indicator)))
        if accepted:
            next_index = int(np.searchsorted(GRID, end, side='right'))
            values[index:next_index] = observe(GRID[index:next_index], t, end, yf)
            index = next_index
            t, y = end, yf[-1].copy()
        growth = 4. if indicator == 0 else .9*(atol/indicator)**(1/7)
        h = step*np.clip(growth, .2, 4.)
    if index != len(GRID):
        raise ArithmeticError('Missing dense output')
    accepted_steps = [r[1] for r in records if r[2]]
    counts['accepted_macro'] = len(accepted_steps)
    counts['rejected_macro'] = len(records)-len(accepted_steps)
    counts['plans'] = 2*len(records)
    counts['accepted_fine_steps'] = 2*len(accepted_steps)
    return values, dict(counts), setup, records


def radau_abs(model, atol):
    # Relative term negligible on these O(1) states, above SciPy's lower cap.
    sol = solve_ivp(model.f, (model.t0, model.T), model.y0, method='Radau',
                    jac=model.jac, rtol=3e-14, atol=atol, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    work = dict(accepted=len(sol.t)-1, nfev=sol.nfev, njev=sol.njev, nlu=sol.nlu)
    return sol.sol(GRID).T, work, None, None


def timed(case, method, atol, ref):
    start = perf_counter()
    values, work, setup, history = method(case, atol)
    total = perf_counter()-start
    return dict(case=case.name, method=method.__name__, atol=atol,
                total=total, plan=setup, work=work, **norms(values, ref)), history


def run(repeats):
    cases = build_cases()
    refs = {}
    for case in cases:
        with np.load(OUTPUT/(case.name + '_reference.npz')) as data:
            if not np.array_equal(data['grid'], GRID):
                raise ArithmeticError('Reference grids differ')
            refs[case.name] = data['ref']
    configs = [(m, method, atol) for m in cases for method in (controlled, radau_abs)
               for atol in ATOLS]
    baseline = []
    histories = []
    for m, method, tol in configs:
        row, hist = timed(m, method, tol, refs[m.name])
        if hist is not None:
            histories.append(dict(case=m.name, atol=tol, trials=hist))
        baseline.append(row)
        print(m.name, method.__name__, tol, row['error'], row['work'], flush=True)
    save('adaptive_warmup.json', baseline)
    save('adaptive_trials.json', histories)
    rng = random.Random(180611)
    rows = []
    for repetition in range(repeats):
        rng.shuffle(configs)
        for m, method, tol in configs:
            row, _ = timed(m, method, tol, refs[m.name])
            rows.append(dict(repetition=repetition, **row))
        print('adaptive timed repetitions', repetition+1, flush=True)
        save('adaptive_timings.json', rows)
    result = []
    for m, method, tol in configs:
        group = [r for r in rows if (r['case'], r['method'], r['atol']) ==
                 (m.name, method.__name__, tol)]
        assert all(r['error']==group[0]['error'] and r['work']==group[0]['work'] for r in group)
        summary = {k:v for k,v in group[0].items() if k not in ('total','plan','repetition')}
        summary['time_q25_median_q75'] = np.percentile([r['total'] for r in group], [25,50,75]).tolist()
        if method is controlled:
            summary['plan_q25_median_q75'] = np.percentile([r['plan'] for r in group], [25,50,75]).tolist()
        result.append(summary)
    if repeats:
        save('adaptive_summary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=5)
    opts = parser.parse_args()
    if opts.repeats < 1:
        raise ValueError('Need at least one measured repetition')
    with threadpool_limits(limits=1):
        run(opts.repeats)
