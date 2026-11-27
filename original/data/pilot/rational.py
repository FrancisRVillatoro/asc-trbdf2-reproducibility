"""Four rational corrections following a TR-BDF2 predictor, on a fixed mesh.

The model supplies its eigensystem actions and the two physical TR solves.
Time grid, spectral actions, and output cardinal weights are cached by plan.
"""
from collections import Counter
from math import factorial
from time import perf_counter

import mpmath as mp
import numpy as np

NODES = np.arange(7, dtype=float) / 6
D_TR = 1 - 1 / np.sqrt(2.)
GAMMA = 2 * D_TR
BDF_COEF = 1 / (GAMMA * (2 - GAMMA))


def _constant_coefficients():
    # All coefficients below are universal (independent of problem, step, and
    # eigenvalues). High precision avoids losses in the cardinal recombination.
    with mp.workdps(64):
        d = 1 - 1/mp.sqrt(2)
        q = [1, -mp.mpf(2)/3, mp.mpf(1)/5, -mp.mpf(1)/30, mp.mpf(1)/360]
        square = [1, -2*d, d*d]
        den = [sum(a*b for j,a in enumerate(q) for k,b in enumerate(square) if j+k==i)
               for i in range(7)]
        nodes = [mp.mpf(i)/6 for i in range(7)]
        cardinal = mp.inverse(mp.matrix([[s**k for k in range(7)] for s in nodes]))
        rnum = np.zeros((7,7))
        wnum = np.zeros((7,7,7))
        for i,theta in enumerate(nodes):
            r = [sum(den[j] * theta**(k-j) / factorial(k-j) for j in range(k+1))
                 for k in range(7)]
            rnum[i] = [float(v) for v in r]
            # These are symbolic divisions by z after cancellation of the
            # constant coefficient. There is no numerical division by h*lambda.
            moments = [[a-b for a,b in zip(r[1:],den[1:])] + [0]]
            for k in range(1,7):
                old = moments[-1]
                moments.append([k*old[j] - theta**k*den[j] for j in range(1,7)] + [0])
            for j in range(7):
                wnum[i,j] = [float(sum(cardinal[k,j]*moments[k][l] for k in range(7)))
                             for l in range(7)]
        # At theta=1 the numerator is exactly P_HO(z) (1-d z)^2 of degree
        # four. Enforce its two exact zeros even for extreme spectral values.
        p_end = [1,mp.mpf(1)/3,mp.mpf(1)/30]
        rnum[-1] = [float(sum(a*b for j,a in enumerate(p_end)
                              for k,b in enumerate(square) if j+k==i))
                    for i in range(7)]
        return np.array([float(v) for v in den]),rnum,wnum


_constant_start = perf_counter()
_DEN, _R_NUM, _W_NUM = _constant_coefficients()
METHOD_CONSTANTS_SECONDS = perf_counter() - _constant_start


def _horner(coeff, z):
    value = np.zeros(coeff.shape[:-1]+(len(z),))
    for k in range(coeff.shape[-1]-1,-1,-1):
        value *= z
        value += coeff[...,k,None]
    return value


def spectral_weights(z):
    """Return arrays R[i,l], W[i,j,l] at the seven nodes and all eigenvalues."""
    z = np.asarray(z, dtype=float)
    if z.ndim!=1 or not np.isfinite(z).all() or np.any(z>0):
        raise ValueError("Expected finite nonpositive real spectral arguments")
    r = np.empty((7,z.size))
    w = np.empty((7,7,z.size))
    small = abs(z)<=1
    for mask,reverse in ((small,False),(~small,True)):
        if not mask.any():
            continue
        arg = 1/z[mask] if reverse else z[mask]
        power_order = slice(None,None,-1 if reverse else 1)
        den = _horner(_DEN[power_order],arg)
        r[:,mask] = _horner(_R_NUM[:,power_order],arg)/den
        w[:,:,mask] = _horner(_W_NUM[:,:,power_order],arg)/den
    return r,w


def _lagrange(theta,nodes):
    out = np.ones((len(theta),len(nodes)))
    for j,cj in enumerate(nodes):
        for l,cl in enumerate(nodes):
            if j!=l:
                out[:,j] *= (theta-cl)/(cj-cl)
    return out


_PRED_CARDINAL = _lagrange(NODES,np.array([0.,GAMMA,1.]))


class RationalPlan:
    """Preparation shared by repeated trajectories on the identical fixed mesh."""
    def __init__(self, model, N, t0, T, grid):
        if int(N)!=N or N<1 or T<=t0:
            raise ValueError("Require a positive number of steps and T>t0")
        grid = np.asarray(grid,dtype=float)
        if (grid.ndim!=1 or not np.isfinite(grid).all() or np.any(np.diff(grid)<0)
                or np.any(grid<t0) or np.any(grid>T)):
            raise ValueError("Observation times must be an ordered grid inside [t0,T]")
        self.model, self.nsteps, self.t0 = model, int(N), float(t0)
        self.h = (T-t0)/self.nsteps
        x = (grid-t0)/self.h
        owner = np.clip(np.floor(x).astype(int),0,self.nsteps-1)
        self.cuts = np.searchsorted(owner,np.arange(self.nsteps+1))
        # R_theta and every W_theta,j are polynomials in theta of degree ≤6,
        # including the continuous limiting weights at z=0. Hence this is
        # exact dense output of the fourth sweep in exact arithmetic.
        self.output_basis = _lagrange(np.clip(x-owner,0.,1.),NODES)
        self.R, weights = spectral_weights(self.h*np.asarray(model.eig))
        self.hW = weights*self.h
        self.times = self.t0+self.h*(np.arange(self.nsteps)[:,None]+NODES[None,:])


def solve_rational(plan,y0):
    """Return observed physical values (ntimes, dimension) and work counts."""
    model = plan.model
    y = np.array(y0,dtype=float,copy=True)
    if y.shape!=(plan.R.shape[-1],):
        raise ValueError("Initial state and spectrum must have equal dimension")
    h = plan.h
    shift = D_TR*h
    output = np.empty((len(plan.output_basis),len(y)))
    counts = Counter(steps=0,stage_solves=0,newton_iterations=0,jacobian=0,
                     linear_solves=0,f=0,g=0,rejected=0)
    g_batch = model.g_batch if hasattr(model,"g_batch") else model.g
    for step,times in enumerate(plan.times):
        t = times[0]
        f0 = model.f(t,y)
        counts["f"] += 1
        yg = model.solve_stage(t+GAMMA*h,y+shift*f0,shift,y,counts)
        # Equivalent BDF row avoids a second evaluation of f at the gamma stage.
        y1 = model.solve_stage(times[-1],BDF_COEF*yg+(1-BDF_COEF)*y,shift,yg,counts)
        stages = _PRED_CARDINAL @ np.stack((y,yg,y1))
        base = plan.R*model.to_modes(y)
        for sweep in range(4):
            split_values = model.to_modes(g_batch(times,stages))
            updated = base+np.einsum("ijn,jn->in",plan.hW,split_values,optimize=False)
            stages = model.from_modes(updated)
            stages[0] = y
        start,end = plan.cuts[step:step+2]
        output[start:end] = plan.output_basis[start:end] @ stages
        y = stages[-1].copy()
    counts["steps"] = plan.nsteps
    counts["stage_solves"] = 2*plan.nsteps
    counts["g"] += 28*plan.nsteps
    counts["g_batches"] = 4*plan.nsteps
    counts["forward_transforms_batches"] = 5*plan.nsteps
    counts["inverse_transforms_batches"] = 4*plan.nsteps
    return output,dict(counts)
