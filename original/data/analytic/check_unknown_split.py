"""Order probes with a full Jacobian taken initially or at each time step.

Two dimensional, high precision order check for the rational construction with
B = f_u(0,u0) fixed over [0,1]. The negative semidefinite reference operator
belongs only to the manufactured-problem definition.
"""
import json
from pathlib import Path
import mpmath as mp

mp.mp.dps = 65
one = mp.mpf(1)
d = one-1/mp.sqrt(2)
gamma = 2*d
beta = (1-d)/2
nodes = [one*j/6 for j in range(7)]
V = mp.matrix([[s**k for k in range(7)] for s in nodes])
invV = V**-1
Q = [one,-2*one/3,one/5,-one/30,one/360]
D = [sum(q*a for i,q in enumerate(Q) for j,a in enumerate([one,-2*d,d*d])
         if i+j==m) for m in range(7)]


def rational_weights(theta,z):
    numer = [sum(D[i]*theta**(k-i)/mp.factorial(k-i) for i in range(k+1))
             for k in range(7)]
    denom_value = mp.polyval(D[::-1],z)
    R = mp.polyval(numer[::-1],z)/denom_value
    numer = [(a-b) for a,b in zip(numer,D)][1:]
    moments=[]
    for k in range(7):
        moments.append(mp.polyval(numer[::-1],z)/denom_value)
        next_numer = [(k+1)*(numer[i] if i<len(numer) else 0)-theta**(k+1)*D[i]
                      for i in range(1,7)]
        numer=next_numer
    return [R,*list(mp.matrix([moments])*invV)]


def matvec(M,u):
    return (M[0]*u[0]+M[1]*u[1],M[2]*u[0]+M[3]*u[1])


def add(u,v,a=one):
    return tuple(x+a*y for x,y in zip(u,v))


def spectral_matrix(M,a,b,ra,rb):
    coef=(rb-ra)/(b-a)
    intercept=ra-coef*a
    return [coef*M[0]+intercept,coef*M[1],coef*M[2],coef*M[3]+intercept]


def make_problem(lam):
    def truth(t):return (mp.sin(t),mp.exp(-t))
    def rhs(t,u):
        exact=truth(t)
        x,y=(u[i]-exact[i] for i in range(2))
        return (mp.cos(t)+(1+t)*mp.sin(x+y),
                -exact[1]+lam*y+mp.cos(t)*mp.sin(2*x-y))
    def jac(t,u):
        exact=truth(t)
        x,y=(u[i]-exact[i] for i in range(2))
        a=(1+t)*mp.cos(x+y)
        b=mp.cos(t)*mp.cos(2*x-y)
        return (a,a,2*b,lam-b)
    return truth,rhs,jac


def rational_actions(B,h):
    z=[h*e for e in B]
    trace=z[0]+z[3]
    disc=mp.sqrt((z[0]-z[3])**2+4*z[1]*z[2])
    a,b=(trace-disc)/2,(trace+disc)/2
    if a==b:raise ValueError("This small validation kernel assumes distinct eigenvalues")
    actions=[]
    for theta in nodes:
        lo,hi=rational_weights(theta,a),rational_weights(theta,b)
        actions.append([spectral_matrix(z,a,b,p,q) for p,q in zip(lo,hi)])
    inv=spectral_matrix(z,a,b,1/(1-d*a),1/(1-d*b))
    return actions,inv


def march(f,jac,u0,N,sweeps,per_step):
    h=one/N
    y=u0
    history=[y]
    B=None
    def remainder(t,u):return add(f(t,u),matvec(B,u),-1)
    def implicit(guess,base,t):
        for k in range(128):
            new=matvec(inv,add(base,remainder(t,guess),d*h))
            if max(abs(x-y) for x,y in zip(new,guess))<mp.mpf('1e-56'):
                return new
            guess=new
        raise RuntimeError("TR predictor fixed point failed")
    for n in range(N):
        t=n*h
        if n==0 or per_step:
            B=jac(t,y)
            actions,inv=rational_actions(B,h)
        f0=f(t,y)
        st=implicit(y,add(y,f0,d*h),t+gamma*h)
        fg=f(t+gamma*h,st)
        en=implicit(st,add(y,add(f0,fg),beta*h),t+h)
        fend=f(t+h,en)
        U=[add(add(y,add(en,y,-1),s*(2-s)),fend,-s*(1-s)*h) for s in nodes]
        for k in range(sweeps):
            g=[remainder(t+s*h,u) for s,u in zip(nodes,U)]
            U=[]
            for row in actions:
                val=matvec(row[0],y)
                for W,v in zip(row[1:],g):val=add(val,matvec(W,v),h)
                U.append(val)
        y=U[-1]
        history.append(y)
    return history


def main():
    results={}
    for per_step,sweeps in [(False,4),(False,2),(True,1),(True,2)]:
        rows=[]
        for N in (4,8,16,32,64):
            lam=-one*N*N
            truth,f,jac=make_problem(lam)
            history=march(f,jac,truth(mp.mpf(0)),N,sweeps,per_step)
            err=max(abs(a-b) for j,u in enumerate(history)
                    for a,b in zip(u,truth(one*j/N)))
            rate=None if not rows else mp.log(mp.mpf(rows[-1]['error'])/err,2)
            rows.append(dict(N=N,error=str(err),order=None if rate is None else float(rate)))
        mode=("updated" if per_step else "initial")+f"_J_{sweeps}_sweeps"
        results[mode]=rows
        print(mode, [(r["N"],float(r["error"]),r["order"]) for r in rows], flush=True)
    for name in ("initial_J_4_sweeps","updated_J_2_sweeps"):
        assert max(abs(r['order']-6) for r in results[name][-2:])<0.6, results[name]
    record={'test':'only_full_f_and_jacobian','lambda':'-h^-2','digits':mp.mp.dps,
            'coupling':"e1'=(1+t)sin(e1+e2), e2'=lambda*e2+cos(t)sin(2e1-e2)",
            'true':'(sin(t),exp(-t))','fixed_point_TR_stages':True,'max_nodal_errors':results}
    Path(__file__).with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':main()
