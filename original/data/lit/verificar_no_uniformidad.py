"""Simulate all time steps of the physical TR-BDF2/filter/HO(2,4) map.

Runs two admissible auxiliary polynomials at c=-h**-14. Uses material jets
of the physical vector field, full triangular solves, and no reset between
steps. Reference terminal limit is used only to evaluate the results.
"""
import json
from math import comb, factorial
from pathlib import Path

import mpmath as mp
import sympy as sp

mp.mp.dps = 210
d = 1 - 1 / mp.sqrt(2)
a = (1 - d) / 2
t, y, w, x, lam, mu = sp.symbols("t y w x lam mu")
state = sp.Matrix([y, w, x])
rhs = sp.Matrix([3*t**2 + lam*(y-t**3), mu*w+(y-t**3)**2, w**2])
jets = [state]
for _ in range(4):
    jets.append(jets[-1].diff(t) + jets[-1].jacobian(state) * rhs)
# Express material jets in e only after differentiating in physical variables.
e = sp.Symbol("e")
compiled = []
for jet in jets:
    physical = jet.col_join(jet.jacobian(state).reshape(9, 1))
    reduced = physical.subs(y, e+t**3).applyfunc(sp.expand)
    compiled.append(sp.lambdify((t, e, w, x, lam, mu), reduced, "mpmath", cse=True))


def evaluate(time, value, rates, h, coefs):
    result, derivative = mp.zeros(3, 1), mp.zeros(3)
    for k, coefficient in enumerate(coefs):
        data = compiled[k](time, value[0]-time**3, value[1], value[2], *rates)
        weight = coefficient*h**k
        for i in range(3):
            result[i] += weight*data[i]
            for j in range(3):
                derivative[i,j] += weight*data[3+3*i+j]
    return result, derivative


def solve_lower(matrix, rhs_value):
    solution = mp.zeros(3, 1)
    for j in range(3):
        solution[j] = (rhs_value[j] - sum(matrix[j,k]*solution[k] for k in range(j)))/matrix[j,j]
    return solution


def run(N, auxiliary):
    h = mp.mpf(1)/N
    b, c = -mp.mpf(1), -h**-14
    rates = b/h, c/h
    left = [sum(auxiliary[k]/factorial(r-k) for k in range(min(r, len(auxiliary)-1)+1))
            for r in range(4)]
    P = [1, mp.mpf(1)/3, mp.mpf(1)/30]
    Q = [1, -mp.mpf(2)/3, mp.mpf(1)/5, -mp.mpf(1)/30, mp.mpf(1)/360]

    def rhs_at(time, value):
        ev = value[0]-time**3
        return mp.matrix([3*time**2+rates[0]*ev, rates[1]*value[1]+ev**2, value[1]**2])

    def stage(time, known):
        yv = (known[0]+d*h*(3*time**2-rates[0]*time**3))/(1-d*b)
        wv = (known[1]+d*h*(yv-time**3)**2)/(1-d*c)
        return mp.matrix([yv,wv,known[2]+d*h*wv**2])

    current = mp.zeros(3, 1)
    max_reset = mp.mpf(0)
    max_x_increment_discrepancy = mp.mpf(0)
    first_increment = None
    max_stage_w = mp.mpf(0)
    max_w_neutral_deviation = mp.mpf(0)
    for n in range(N):
        t0, t1 = n*h, (n+1)*h
        middle = t0+2*d*h
        f0 = rhs_at(t0,current)
        internal = stage(middle, current+d*h*f0)
        U = stage(t1, current+a*h*(f0+rhs_at(middle,internal)))
        right, _ = evaluate(t1,U,rates,h,auxiliary)
        previous, _ = evaluate(t0,current,rates,h,left)
        _, hJ = evaluate(t1,U,rates,h,[0,1])
        B = mp.zeros(3)
        for coeff in reversed(auxiliary):
            B = B*hJ+coeff*mp.eye(3)
        W = U-solve_lower(B,right-previous)
        H, HJ = evaluate(t1,W,rates,h,Q)
        target, _ = evaluate(t0,current,rates,h,P)
        V = W-solve_lower(HJ,H-target)
        dx = V[2]-current[2]
        if first_increment is None:
            first_increment = dx
        max_x_increment_discrepancy = max(max_x_increment_discrepancy, abs(dx-first_increment))
        max_reset = max(max_reset, abs(W[0]-t1**3), abs(V[0]-t1**3), abs(V[1]))
        max_stage_w = max(max_stage_w, abs(internal[1]), abs(U[1]), abs(W[1]))
        max_w_neutral_deviation = max(max_w_neutral_deviation,abs(W[2]-current[2]))
        current = V
    E = (1-mp.sqrt(2))*(-5-2*mp.sqrt(2))/(-3-mp.sqrt(2))**2
    limit = -E**4/45
    assert max_reset < mp.mpf("1e-145") and max_x_increment_discrepancy < mp.mpf("1e-145")
    assert abs(current[2]/limit-1) < mp.mpf(1000)*h**14
    return {"N": N, "terminal_x":mp.nstr(current[2],30),"limit":mp.nstr(limit,30),
            "relative_difference":mp.nstr(abs(current[2]/limit-1),8),
            "max_reset_residual":mp.nstr(max_reset,5),
            "max_increment_difference":mp.nstr(max_x_increment_discrepancy,5),
            "max_stage_w":mp.nstr(max_stage_w,5),
            "max_Wx_minus_xn":mp.nstr(max_w_neutral_deviation,5)}


if __name__ == "__main__":
    filters = {"1-z":[mp.mpf(1),mp.mpf(-1)],
               "(1-dz)^3":[mp.mpf(comb(3,k))*(-d)**k for k in range(4)]}
    report = {name:[run(n,coefs) for n in (4,8,16,32)] for name,coefs in filters.items()}
    path = Path(__file__).with_name("no_uniformidad.json")
    path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(path)
