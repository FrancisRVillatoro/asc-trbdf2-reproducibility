"""Uniform-order probe for a defective dissipative generator on alternating meshes.

Requires mpmath. Apply each rational function F to zI-2zN by Hermite
calculus, F(zI-2zN)=F(z)I-2z F'(z)N with N^2=0.
"""
import json
from pathlib import Path
import mpmath as mp

mp.mp.dps = 65
one = mp.mpf(1)
d = one-1/mp.sqrt(2)
gamma = 2*d
nodes = [one*j/6 for j in range(7)]
checks = [one*j/12 for j in range(13)]
card = mp.matrix([[s**k for k in range(7)] for s in nodes])**-1
check_card = mp.matrix([[s**k for k in range(7)] for s in checks])*card
Q = [one,-2*one/3,one/5,-one/30,one/360]
factor = [one,-2*d,d*d]
D = [sum(q*r for i,q in enumerate(Q) for j,r in enumerate(factor) if i+j==k)
     for k in range(7)]

def numerator_rows(theta):
    prop = [sum(D[j]*theta**(k-j)/mp.factorial(k-j) for j in range(k+1))
            for k in range(7)]
    moments = [[a-b for a,b in zip(prop,D)][1:]+[0]]
    for k in range(1,7):
        moments.append([k*moments[-1][j]-theta**k*D[j] for j in range(1,7)]+[0])
    weights = [[sum(card[k,j]*moments[k][i] for k in range(7)) for i in range(7)]
               for j in range(7)]
    return [prop,*weights]

def action(coef,z):
    value,deriv=mp.polyval(list(reversed(coef)),z,derivative=True)
    denom,slope=mp.polyval(list(reversed(D)),z,derivative=True)
    return (coef[0]/D[0], value/denom, -2*z*(deriv*denom-value*slope)/denom**2)

def apply(a,v):
    slow,fast,cross=a
    return mp.matrix([slow*v[0],fast*v[1]+cross*v[2],fast*v[2]])

def make_problem(N):
    rate=mp.mpf(N)**2
    A=mp.matrix([[0,0,0],[0,-rate,2*rate],[0,0,-rate]])
    def exact(t):
        return mp.matrix([mp.sin(t),mp.exp(-t),mp.cos(2*t)/2])
    def remainder(t,u):
        q=exact(t)
        e=u-q
        return (mp.matrix([mp.cos(t),-q[1],-mp.sin(2*t)])-A*q+
                mp.matrix([mp.sin(e[0]+e[1]+e[2]),mp.sin(e[0])-mp.sin(e[2]),
                           mp.sin(2*e[0]+e[1])]))
    def jac(t,u):
        x,y,z=u-exact(t)
        a,b=mp.cos(x+y+z),mp.cos(2*x+y)
        return A+mp.matrix([[a,a,a],[mp.cos(x),0,-mp.cos(z)],[2*b,b,0]])
    return A,exact,remainder,jac

def implicit(A,g,jac,t,rhs,h,initial):
    u=initial.copy()
    for _ in range(16):
        delta=mp.lu_solve(mp.eye(3)-d*h*jac(t,u),rhs+d*h*(A*u+g(t,u))-u)
        u+=delta
        if mp.norm(delta,mp.inf)<mp.mpf("1e-54"):
            return u
    raise RuntimeError("TR-BDF2 stage did not converge")

def march(N):
    A,exact,g,jac=make_problem(N)
    small=one/N**3
    big=one/N-small
    steps=[big,small]
    actions={h:[[action(coef,h*A[1,1]) for coef in numerator_rows(s)] for s in nodes]
             for h in steps}
    y=exact(0)
    nodal=dense=mp.mpf(0)
    t=0
    for _ in range(N):
        for h in steps:
            f0=A*y+g(t,y)
            yg=implicit(A,g,jac,t+gamma*h,y+d*h*f0,h,y)
            w=1/(gamma*(2-gamma))
            y1=implicit(A,g,jac,t+h,w*yg+(1-w)*y,h,yg)
            fend=A*y1+g(t+h,y1)
            stages=[y+s*(2-s)*(y1-y)-s*(1-s)*h*fend for s in nodes]
            for _ in range(4):
                gs=[g(t+s*h,u) for s,u in zip(nodes,stages)]
                stages=[apply(row[0],y)+h*sum((apply(a,v) for a,v in zip(row[1:],gs)),mp.matrix(3,1))
                        for row in actions[h]]
            y=stages[-1]
            output=check_card*mp.matrix([list(u) for u in stages])
            for i,s in enumerate(checks):
                dense=max(dense,mp.norm(output[i,:].T-exact(t+s*h),mp.inf))
            t+=h
            nodal=max(nodal,mp.norm(y-exact(t),mp.inf))
    return dict(N=N,H=float(big),step_ratio=float(big/small),nodal=float(nodal),dense=float(dense))

def main():
    rows=[]
    for N in (4,8,16,32,64,128,256):
        row=march(N)
        if rows:
            for key in ("nodal","dense"):
                row[key+"_rate"]=float(mp.log(rows[-1][key]/row[key])/mp.log(rows[-1]["H"]/row["H"]))
        rows.append(row)
        print(row,flush=True)
    assert all(5.6<r["dense_rate"]<6.5 for r in rows[-2:])
    Path(__file__).with_suffix(".json").write_text(json.dumps(rows,indent=2)+"\n")

if __name__=="__main__":
    main()
