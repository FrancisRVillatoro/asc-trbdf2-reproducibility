"""Exact Peano moments and independent stiff scalar tests of the stage lift."""
import json
from pathlib import Path
import sympy as sp
import mpmath as mp

def check_polynomials():
    theta = sp.Symbol("theta", real=True)
    d = 1 - sp.sqrt(2)/2
    gamma = 2*d
    w = (1-d)/2
    lag_a = theta*(theta-1)/(gamma*(gamma-1))
    lag_b = theta*(theta-gamma)/(1-gamma)
    for n in range(3, 11):
        # Integral of (a-s)_+^j s^(n-3) on the unit interval.
        def integral(a, j):
            return a**(n-2+j)*sp.factorial(n-3)*sp.factorial(j)/sp.factorial(n-2+j)
        q3_coef=n*(n-1)*(n-2)
        k_a=integral(gamma,2)/2 - d*integral(gamma,1)
        k_b=integral(1,2)/2 - w*integral(gamma,1) - d*integral(1,1)
        k_i=(integral(theta,2)-lag_a*integral(gamma,2)-lag_b*integral(1,2))/2
        targets=(gamma**n-d*n*gamma**(n-1), 1-n*(w*gamma**(n-1)+d),theta**n-lag_a*gamma**n-lag_b)
        for k,target in zip((k_a,k_b,k_i),targets):
            assert sp.simplify(q3_coef*k-target)==0
    return {"stage_and_interpolation_moments_verified": list(range(3,11))}

def check_stiff(z):
    mp.mp.dps=100
    h=mp.mpf("0.03125")
    t=mp.mpf("0.3125")
    a=z/h
    d=1-1/mp.sqrt(2)
    gamma=2*d
    w=(1-d)/2
    q=lambda s: mp.exp(t+h*s)
    f=lambda s,u: a*(u-q(s))+q(s)+mp.sin(u-q(s))
    # Solve the two original implicit stages with the full physical right side.
    def solve(rhs,s):
        u=q(s)
        for _ in range(10):
            step=(u-d*h*f(s,u)-rhs)/(1-d*h*(a+mp.cos(u-q(s))))
            u-=step
            if abs(step)<mp.mpf("1e-95"):
                break
        return u
    y0=q(0)
    ua=solve(y0+d*h*f(0,y0),gamma)
    ub=solve(y0+w*h*(f(0,y0)+f(gamma,ua)),1)
    def plus(x):
        return max(x,mp.mpf(0))
    def Q(kernel, knots):
        return h**3*mp.quad(lambda s: kernel(s)*q(s),knots)
    ra=Q(lambda s:(gamma-s)**2/2-d*(gamma-s),[0,gamma])
    rb=Q(lambda s:(1-s)**2/2-w*plus(gamma-s)-d*(1-s),[0,gamma,1])
    def jacbar(u,s):
        delta=u-q(s)
        return a+mp.sinc(delta)
    ea=ra/(1-d*h*jacbar(ua,gamma))
    eb=(rb+(w/d)*(ea-ra))/(1-d*h*jacbar(ub,1))
    theta=mp.mpf("0.375")
    la=theta*(theta-1)/(gamma*(gamma-1))
    lb=theta*(theta-gamma)/(1-gamma)
    k=lambda s:(plus(theta-s)**2-la*plus(gamma-s)**2-lb*(1-s)**2)/2
    lifted=Q(k,[0,theta,gamma,1])+la*ea+lb*eb
    direct=q(theta)-((1-la-lb)*y0+la*ua+lb*ub)
    discrepancies=[abs(q(gamma)-ua-ea),abs(q(1)-ub-eb),abs(lifted-direct)]
    assert max(discrepancies)<mp.mpf("1e-90")
    return {"hA":str(z),"stage_a_error":mp.nstr(ea,9),"stage_b_error":mp.nstr(eb,9),
            "full_profile_error_at_theta":mp.nstr(lifted,9),"max_identity_residual":mp.nstr(max(discrepancies),6)}

if __name__=="__main__":
    result=check_polynomials()
    result["nonlinear_single_step"]=[check_stiff(i) for i in (0,-1,-100,-10**15)]
    print(json.dumps(result,indent=2))
    Path(__file__).with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n")
