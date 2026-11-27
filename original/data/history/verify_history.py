"""High-precision off-grid check of history quadrature, startup, and convergence."""
import json
from pathlib import Path
import mpmath as mp
import numpy as np

from ap7 import HISTORY, HistoryPlan, solve
from verify_kernel import Prepared, trajectory_reference, moments_reference, weight_data


class LinearTest:
    eig=np.array([-2.])
    from_modes=to_modes=staticmethod(np.asarray)
    def g(self,t,v): return 5*v
    g_batch=g
    def f(self,t,v): return 3*v
    def solve_stage(self,t,rhs,shift,guess,counters): return rhs/(1.-3*shift)


class PolynomialTest:
    eig=np.array([0.])
    from_modes=to_modes=staticmethod(np.asarray)
    def g(self,t,v): return np.broadcast_to(np.asarray(t)[...,None]**6,np.shape(v))
    g_batch=g
    f=g
    def solve_stage(self,t,rhs,shift,guess,counters): return rhs+shift*t**6


class PreparedHistory(Prepared):
    # Prepared.g_batch in the independent kernel test uses array indexing.
    def g(self,t,y):
        return super().g_batch(np.array([t]),y[None,:])[0]


def reference_for_history(grid,n):
    # Recompute startup independently, then use direct high-precision moments
    # on [-6,...,0] at each requested theta (no interpolation from present nodes).
    seed=trajectory_reference(np.arange(7)/n,n)
    with mp.workdps(68):
        d,den,_,_ = weight_data()
        card = mp.matrix([[mp.mpf(c)**j for j in range(7)] for c in HISTORY]).__pow__(-1)
        def g(t,y):
            a,b=y[0]-mp.sin(t),y[1]-mp.exp(-t)
            return mp.matrix([mp.cos(t)+mp.sin(a+b), 15*mp.exp(-t)+mp.sin(2*a-b)])
        h=mp.mpf(1)/n
        hist=[g(k*h,mp.matrix(u)) for k,u in enumerate(seed)]
        y=mp.matrix(seed[-1])
        result=[]
        for step in range(6,n):
            def eval_at(theta):
                value=[]
                for coord,lam in enumerate([0,-16]):
                    rr,mom=moments_reference(lam*h,theta,d,den)
                    w=list(mp.matrix([mom])*card)
                    value.append(rr*y[coord]+h*sum(a*v[coord] for a,v in zip(w,hist)))
                return mp.matrix(value)
            for obs in grid:
                if min(int(obs*n),n-1)==step:
                    result.append([float(v) for v in eval_at(mp.mpf(float(obs))*n-step)])
            y=eval_at(mp.mpf(1))
            hist=hist[1:]+[g((step+1)*h,y)]
    return np.array(result)


def main():
    n=10
    grid=np.linspace(.601,1,23)
    model=PreparedHistory()
    arr,counts,_=solve(HistoryPlan(model,n,0,1,grid),np.array([0.,1.]))
    oracle=reference_for_history(grid,n)
    diff=float(np.max(abs(arr-oracle)))
    assert diff<3e-13 and counts["g"]==178 and counts["history_single_g_calls"]==3
    linear=LinearTest()
    errors=[]
    grid=np.linspace(0.,1.,81)
    for n in (16,32,64,128):
        out,_,_=solve(HistoryPlan(linear,n,0,1,grid),[1.])
        errors.append(float(np.max(abs(out[:,0]-np.exp(3*grid)))))
    orders=np.log2(np.array(errors[:-1])/errors[1:])
    assert min(orders[-2:])>5.7
    polynomial=PolynomialTest()
    errors_t6=[]
    for n in (8,16,32):
        val,_,_=solve(HistoryPlan(polynomial,n,0,1,[1.]),[0.])
        e=float(val[-1,0]-1/7)
        errors_t6.append(e)
        assert abs(e+n**(-6)/105)<1.e-14
    result=dict(errors_t6_n8_16_32=errors_t6,max_dense_error_against_history_reference=diff,
                history_nodes=HISTORY.tolist(),test_linear="A=-2, g(y)=5y, y(0)=1; T=1",
                steps=[16,32,64,128],errors=errors,orders=orders.tolist(),counts_N10=counts)
    Path(__file__).with_name("validation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
