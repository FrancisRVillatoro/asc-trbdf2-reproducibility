"""Fixed-grid matched trajectory error tests. Place beside the pilot directory."""
import json
from collections import Counter
from pathlib import Path
import os
import platform
import random
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import eigh_tridiagonal
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / 'pilot'
sys.path.insert(0, str(PILOT))
from models import Coupled, ReactionDiffusion
from rational import (D_TR, GAMMA, BDF_COEF, NODES, _PRED_CARDINAL,
                      _DEN, _R_NUM, _W_NUM, _horner, _lagrange)
from run import GRID, norms, run_config


def modal_action(jac, h):
    if hasattr(jac, 'tocsc'):
        # For the symmetric tridiagonal Jacobian of the Allen-Cahn test.
        eig, V = eigh_tridiagonal(jac.diagonal(), jac.diagonal(1),
                                   check_finite=False)
        to_modal = V
    else:
        eig, V = np.linalg.eig(jac)
        if not np.isrealobj(eig):
            raise ArithmeticError('The two-dimensional example requires real spectrum')
        to_modal = np.linalg.inv(V).T
    z = h*eig
    # The measured interval of z is modest in magnitude and includes positive
    # numbers. Finite Horner evaluation, including coefficients at z=0.
    den = _horner(_DEN, z)
    if np.min(abs(den)) < 1.e-10 or not np.isfinite(den).all():
        raise ArithmeticError('Jacobian eigenvalue too close to a weight pole')
    R = _horner(_R_NUM, z)/den
    W = h*_horner(_W_NUM, z)/den
    return to_modal, V.T, R, W


def with_updated_jacobian(m, N):
    start = perf_counter()
    h = (m.T-m.t0)/N
    y = m.y0.copy()
    shift = D_TR*h
    x = (GRID-m.t0)/h
    owner = np.clip(np.floor(x).astype(int), 0, N-1)
    cuts = np.searchsorted(owner, np.arange(N+1))
    basis = _lagrange(np.clip(x-owner, 0., 1.), NODES)
    step_times = m.t0+h*(np.arange(N)[:,None]+NODES[None,:])
    out = np.empty((len(GRID),len(y)))
    counts = Counter()
    for step,tt in enumerate(step_times):
        jac = m.jac(tt[0], y)
        to_mode, to_phys, R, hW = modal_action(jac,h)
        f0 = m.f(tt[0], y)
        counts['f'] += 1
        yg = m.solve_stage(tt[0]+GAMMA*h, y+shift*f0, shift, y, counts)
        y1 = m.solve_stage(tt[-1], BDF_COEF*yg+(1-BDF_COEF)*y, shift, yg, counts)
        U = _PRED_CARDINAL @ np.stack((y, yg, y1))
        base = R*(y@to_mode)
        for _ in range(2):
            residual = m.f(tt,U) - (jac@U.T).T
            rhs = residual@to_mode
            U = (base+np.einsum('ijn,jn->in',hW,rhs,optimize=False)) @ to_phys
            U[0] = y
        a,b = cuts[step:step+2]
        out[a:b] = basis[a:b] @ U
        y = U[-1].copy()
    elapsed = perf_counter()-start
    counts.update(steps=N, frozen_jacobians=N, eigendecompositions=N, residual_nodes=14*N)
    return out,dict(counts),elapsed


def main():
    controls = [(Coupled(), [1e-5,1e-8]), (ReactionDiffusion(96,False),[1e-5,1e-8])]
    pairs = json.loads((PILOT/'measurements'/'pairs.json').read_text())
    cfg = []; calibration=[]; references={}; repeats=7
    for m,budgets in controls:
        with np.load(PILOT/'measurements'/(m.name+'_reference.npz')) as data:
            assert np.array_equal(GRID,data['grid'])
            ref=data['ref']
            references[m.name]=ref
        errors={}
        def probe(kind,n):
            key=(kind,n)
            if key not in errors:
                if kind=='J2':
                    v,_,_=with_updated_jacobian(m,n)
                    er=norms(v,ref)['error']
                else:
                    er=run_config(m,'rational',n,ref)['error']
                errors[key]=er
                calibration.append(dict(case=m.name,mode=kind,N=n,error=er))
            return errors[key]
        for budget in budgets:
            target_n=next(p['N'] for p in pairs if p['case']==m.name and p['target']==budget)
            best=None
            for nbase in range(target_n,target_n+16):
                target=probe('A4',nbase)
                if target>budget:
                    continue
                low,high=0,2
                while probe('J2',high)>target:
                    low, high=high,2*high
                    if high>2048:
                        raise RuntimeError('calibration exceeded 2048 steps')
                while high-low>1:
                    mid=(low+high)//2
                    if probe('J2',mid)>target:
                        low=mid
                    else:
                        high=mid
                for n in range(max(low,1),high+1):
                    v=probe('J2',n)
                    if v>budget:
                        continue
                    ratio=max(v,target)/min(v,target)
                    if best is None or ratio<best[0]:
                        best=(ratio,nbase,n,target,v)
                if best and best[0]<1.35:
                    break
            if not best or best[0]>1.4:
                raise RuntimeError('Failed to obtain a matched pair')
            ratio,nbase,n,base_err,j_err=best
            cfg.append(dict(case=m.name,budget=budget,A4=nbase,J2=n,
                       error_A4=base_err,error_J2=j_err,error_ratio=ratio))
            print('pair',cfg[-1],flush=True)
    runs=[(m,p,kind) for m,_ in controls for p in cfg if m.name==p['case'] for kind in ['A4','J2']]
    rng=random.Random(261118)
    raw=[]; stats={}
    for rep in range(repeats):
        rng.shuffle(runs)
        for m,p,kind in runs:
            n=p[kind]
            ref=references[m.name]
            if kind=='A4':
                r=run_config(m,'rational',n,ref)
                elapsed, er, counts=r['total'],r['error'],r['stats']
            else:
                vals,counts,elapsed=with_updated_jacobian(m,n)
                er=norms(vals,ref)['error']
            assert abs(er-p['error_'+kind])<=1e-14
            raw.append(dict(case=m.name,budget=p['budget'],mode=kind,N=n,
                        seconds=elapsed,error=er,repeat=rep,stats=counts))
        print('repeat',rep+1,flush=True)
    for a in cfg:
        for kind in ['A4','J2']:
            selection=[r['seconds'] for r in raw
                       if r['budget']==a['budget'] and r['case']==a['case'] and r['mode']==kind]
            a[kind+'_s_q25_median_q75']=np.percentile(selection,[25,50,75]).tolist()
        a['time_J2_over_A4']=a['J2_s_q25_median_q75'][1]/a['A4_s_q25_median_q75'][1]
    record=dict(claim='matched fixed-grid spectral implementations, elapsed includes all mesh- and Jacobian-dependent setup and dense output',repeats=repeats,
                observations=len(GRID),python=sys.version,host=platform.platform(),affinity=sorted(os.sched_getaffinity(0)),
                pairs=cfg,raw=raw,calibration=calibration)
    (HERE/'coste_jacobiano.json').write_text(json.dumps(record,indent=2)+'\n')
    for a in cfg:
        print(a,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
