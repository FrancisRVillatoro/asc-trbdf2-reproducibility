"""Full-step verification of the bounded-forcing endpoint obstruction.

All numerical states and both corrector solves are in rotated coordinates.
Material jets are differentiated in the triangular physical coordinates and
transformed by the chain rule. No resetting of components is performed.
"""
import json
from math import factorial
from pathlib import Path

import mpmath as mp
import sympy as sp

mp.mp.dps = 260
d = 1-1/mp.sqrt(2)
a = (1-d)/2
t, y, w, x, alpha, sigma, lam, mu = sp.symbols("t y w x alpha sigma lam mu")
state = sp.Matrix([y, w, x])
e = y-alpha*t**3
rhs = sp.Matrix([lam*e+3*alpha*t**2, mu*w+e**2, w**2+3*sigma*t**2])
jets = [state]
for _ in range(4):
    v = jets[-1]
    jets.append((v.diff(t)+v.jacobian(state)*rhs).applyfunc(sp.expand))
funcs = []
for jet in jets:
    packed = jet.col_join(jet.jacobian(state).reshape(9,1))
    funcs.append(sp.lambdify((t,y,w,x,alpha,sigma,lam,mu),packed,"mpmath",cse=True))


def integrate(N, auxiliary):
    h = mp.mpf(1)/N
    b,c = -mp.mpf(1),-h**-18
    lam,mu = b/h,c/h
    alpha,sigma = h,mp.sqrt(1-h*h)
    rot = mp.matrix([[sigma,0,-alpha],[0,1,0],[alpha,0,sigma]])
    A = rot*mp.diag([lam,mu,0])*rot.T
    P = [1,mp.mpf(1)/3,mp.mpf(1)/30]
    Q = [1,-mp.mpf(2)/3,mp.mpf(1)/5,-mp.mpf(1)/30,mp.mpf(1)/360]
    left = [sum(auxiliary[k]/factorial(j-k) for k in range(min(len(auxiliary)-1,j)+1))
            for j in range(4)]
    max_active = mp.mpf(0)

    def evaluate(time, u, coefs):
        v=rot.T*u
        result, jac = mp.zeros(3,1),mp.zeros(3)
        for j,coef in enumerate(coefs):
            vj = funcs[j](time,*v,alpha,sigma,lam,mu)
            result += coef*h**j*mp.matrix(list(vj)[:3])
            for k in range(3):
                for l in range(3):
                    jac[k,l] += coef*h**j*vj[3+3*k+l]
        return rot*result,rot*jac*rot.T

    def f(time,u):
        v=rot.T*u
        ev=v[0]-alpha*time**3
        return A*u+rot*mp.matrix([3*alpha*time**2-lam*alpha*time**3, ev*ev,3*sigma*time**2+v[1]**2])

    def stage(time,r):
        v=rot.T*r
        yy=(v[0]+d*h*(3*alpha*time**2-lam*alpha*time**3))/(1-d*b)
        ww=(v[1]+d*h*(yy-alpha*time**3)**2)/(1-d*c)
        return rot*mp.matrix([yy,ww,v[2]+d*h*(3*sigma*time**2+ww*ww)])

    def active(time,u):
        nonlocal max_active
        v=rot.T*u
        max_active=max(max_active,abs(v[0]-alpha*time**3),abs(v[1]))

    u=mp.zeros(3,1)
    max_reset=mp.mpf(0)
    for n in range(N):
        t0,t1,m=n*h,(n+1)*h,(n+2*d)*h
        f0=f(t0,u)
        ug=stage(m,u+d*h*f0)
        predictor=stage(t1,u+a*h*(f0+f(m,ug)))
        active(t0,u); active(m,ug); active(t1,predictor)
        residual=evaluate(t1,predictor,auxiliary)[0]-evaluate(t0,u,left)[0]
        hJ=evaluate(t1,predictor,[0,1])[1]
        B=mp.zeros(3)
        for coeff in reversed(auxiliary):
            B=B*hJ+coeff*mp.eye(3)
        W=predictor-mp.lu_solve(B,residual)
        active(t1,W)
        V,J=evaluate(t1,W,Q)
        target=evaluate(t0,u,P)[0]
        u=W-mp.lu_solve(J,V-target)
        yy,ww,_=rot.T*u
        max_reset=max(max_reset,abs(yy-alpha*t1**3),abs(ww))
    neutral=(rot.T*u)[2]-sigma
    expected=-((1-mp.sqrt(2))*(-5-2*mp.sqrt(2))/(-3-mp.sqrt(2))**2)**4/45
    rel=abs(neutral/expected-1)
    assert max_active<1 and rel<100*h**18 and max_reset<mp.mpf("1e-150")
    return {"N":N, "terminal_error_norm":mp.nstr(mp.norm(u-mp.matrix([0,0,1])),35),
            "neutral_signed_error":mp.nstr(neutral,35),"limit":mp.nstr(expected,35),
            "relative_error_to_limit":mp.nstr(rel,10),"max_reset_residual":mp.nstr(max_reset,7),
            "max_abs_cutoff_argument":mp.nstr(max_active,7)}


if __name__=="__main__":
    filt={"1-z":[mp.mpf(1),-mp.mpf(1)],"(1-dz)^3":[mp.mpf(1),-3*d,3*d*d,-d**3]}
    report={key:[integrate(N,p) for N in (4,8,16,32)] for key,p in filt.items()}
    out=Path(__file__).with_name("bounded_cascade.json")
    out.write_text(json.dumps(report,indent=2)+"\n")
    for key,rows in report.items(): print(key,rows[-1])
