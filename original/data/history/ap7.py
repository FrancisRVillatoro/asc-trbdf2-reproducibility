"""Sixth-order rational Adams–Padé history comparator (seven past nodes).

Six steps of the four-sweep rational solver generate the initial history
when seven or more steps are requested. All trajectory-dependent work,
including startup and dense output, is executed on every call to solve.
"""
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"pilot"))
from rational import NODES, RationalPlan, solve_rational, _lagrange

HISTORY = np.arange(-6,1,dtype=float)
# A polynomial sampled on the seven past nodes is evaluated at the seven
# present-step nodes. Matrix entries are method constants and involve no A.
HISTORY_TO_NODES = _lagrange(NODES,HISTORY)


class HistoryPlan:
    def __init__(self,model,N,t0,T,grid):
        if int(N)!=N or N<1 or T<=t0:
            raise ValueError("Require positive step count and T > t0")
        self.model, self.N, self.t0 = model,int(N),float(t0)
        self.h = (T-t0)/N
        self.warm_steps = min(self.N,6)
        grid = np.asarray(grid,float)
        if (grid.ndim!=1 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid)<0)
                or np.any(grid<t0) or np.any(grid>T)):
            raise ValueError("Expected ordered observation times in [t0,T]")
        self.nobs=len(grid)
        times = t0 + np.arange(self.warm_steps+1)*self.h
        if self.warm_steps==N:
            times[-1]=T
        self.prefix = np.searchsorted(grid,times[-1],side="right")
        start_grid = np.unique(np.r_[grid[:self.prefix],times])
        self.start = RationalPlan(model,self.warm_steps,t0,times[-1],start_grid)
        self.prefix_rows = np.searchsorted(start_grid,grid[:self.prefix])
        self.history_rows = np.searchsorted(start_grid,times)
        self.seed_times = times
        if N>6:
            # W^hist = W^stage times the change of cardinal basis, algebraically
            # exact for any z. Accumulate the most recent g separately to preserve
            # constant histories despite the alternating extrapolation weights.
            self.weights = np.einsum("ian,aj->ijn",self.start.hW,HISTORY_TO_NODES[:,:-1])
            self.mass = self.start.hW.sum(axis=1)
            x=(grid[self.prefix:]-t0)/self.h
            owner = np.clip(np.floor(x).astype(int),6,self.N-1)
            self.cuts = np.searchsorted(owner,np.arange(6,self.N+1))+self.prefix
            self.output_basis = _lagrange(np.clip(x-owner,0.,1.),NODES)


def solve(plan,y0):
    model = plan.model
    tic = perf_counter()
    values, stats = solve_rational(plan.start,y0)
    result=np.empty((plan.nobs,len(y0)))
    result[:plan.prefix]=values[plan.prefix_rows]
    stats["startup_g"]=stats["g"]
    stats["history_steps"]=max(0,plan.N-6)
    stats["history_single_g_calls"]=max(0,plan.N-7)
    stats["seed_g_values"]=7 if plan.N>6 else 0
    stats["startup_steps"]=plan.warm_steps
    if plan.N<=6:
        return result,stats,perf_counter()-tic
    seed = values[plan.history_rows]
    gs = np.ascontiguousarray(model.to_modes(model.g_batch(plan.seed_times,seed)))
    if not gs.flags.writeable:
        gs=gs.copy()
    ym = model.to_modes(seed[-1])
    stats["startup_g"]+=7
    stats["g"]+=7
    stats["g_batches"]+=1
    stats["forward_transforms_batches"]+=2
    start_elapsed = perf_counter()-tic
    for k in range(6,plan.N):
        new = (plan.start.R*ym + plan.mass*gs[-1]
               + np.einsum("ijn,jn->in",plan.weights,gs[:-1]-gs[-1],optimize=False))
        stages = model.from_modes(new)
        a,b = plan.cuts[k-6:k-4]
        result[a:b] = plan.output_basis[a-plan.prefix:b-plan.prefix] @ stages
        ym = new[-1]
        stats["inverse_transforms_batches"]+=1
        if k+1<plan.N:
            gs[:-1]=gs[1:]
            gs[-1]=model.to_modes(model.g(plan.t0+(k+1)*plan.h,stages[-1]))
            stats["g"]+=1
            stats["forward_transforms_batches"]+=1
    stats["steps"]=plan.N
    return result,stats,start_elapsed
