"""Verify double precision kernels and a complete trajectory independently."""
import json
from math import factorial
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.fft import dst

import rational as rt


def moments_reference(z, theta, d, denominator):
    """Independent moment recurrences in high precision, before division by z."""
    if z==0:
        r7 = -sum(denominator[j]*theta**(7-j)/factorial(7-j) for j in range(1,7))
        return mp.mpf(1), [theta**(k+1)/(k+1) for k in range(6)] + [720*r7]
    numerator = [sum(denominator[j]*theta**(k-j)/factorial(k-j) for j in range(k+1))
                 for k in range(7)]
    if theta==1:
        scalar = (1+z/3+z**2/30)/(1-2*z/3+z**2/5-z**3/30+z**4/360)
    else:
        scalar = mp.polyval(numerator[::-1],z)/mp.polyval(denominator[::-1],z)
    values = [(scalar-1)/z]
    for k in range(1,7):
        values.append((k*values[-1]-theta**k)/z)
    return scalar,values


def weight_data():
    d = 1-1/mp.sqrt(2)
    q = [1,-mp.mpf(2)/3,mp.mpf(1)/5,-mp.mpf(1)/30,mp.mpf(1)/360]
    s = [1,-2*d,d*d]
    denominator = [sum(a*b for j,a in enumerate(q) for k,b in enumerate(s) if j+k==i)
                   for i in range(7)]
    nodes = [mp.mpf(k)/6 for k in range(7)]
    inv = mp.matrix([[c**k for k in range(7)] for c in nodes])**-1
    return d,denominator,nodes,inv


def weights_check():
    with mp.workdps(225):
        d,den,nodes,inv = weight_data()
        z_values = np.array([0.,-1e-25,-.9,-1.,-10.,-1e4,-1e100])
        r,w = rt.spectral_weights(z_values)
        weights_error = 0.
        r_error = 0.
        for j,z in enumerate(z_values):
            for i,c in enumerate(nodes):
                direct,moments = moments_reference(mp.mpf(z),c,d,den)
                oracle = np.array(list(mp.matrix([moments])*inv),float)
                # Absolute errors scaled by 1+|z| test the decaying weights
                # even at very large |z|.
                err = (1+abs(z))*max(abs(w[i,:,j]-oracle))
                weights_error = max(weights_error,err)
                r_error = max(r_error,abs(r[i,j]-float(direct)))
        assert weights_error < 4e-13 and r_error < 4e-15
        assert abs(r[-1,-1]/(12*1e-200)-1)<5e-14
        return {'max_weight_error_times_1_plus_abs_z':weights_error,
                'max_absolute_propagator_error':r_error}


class Prepared:
    eig = np.array([0.,-16.])
    to_modes = staticmethod(np.asarray)
    from_modes = staticmethod(np.asarray)

    def g_batch(self,t,v):
        x = v[:,0]-np.sin(t)
        y = v[:,1]-np.exp(-t)
        return np.column_stack((np.cos(t)+np.sin(x+y),
                                15*np.exp(-t)+np.sin(2*x-y)))

    def f(self,t,v):
        return self.eig*v+self.g_batch(np.array([t]),v[None,:])[0]

    def solve_stage(self,t,rhs,shift,guess,counters):
        v=guess.copy()
        for _ in range(10):
            for key in ("f","jacobian","newton_iterations","linear_solves"):
                counters[key]+=1
            x,y=v[0]-np.sin(t),v[1]-np.exp(-t)
            a,b=np.cos(x+y),np.cos(2*x-y)
            derivative=np.array([[a,a],[2*b,-16-b]])
            delta=np.linalg.solve(np.eye(2)-shift*derivative,rhs+shift*self.f(t,v)-v)
            v+=delta
            if max(abs(delta)) < 2e-14:
                return v
        raise ValueError("Predictor did not converge")


class SineCoordinates(Prepared):
    def __init__(self):
        self.modal_model=Prepared()

    @staticmethod
    def to_modes(u):
        return dst(u,type=1,norm="ortho",axis=-1)

    from_modes=to_modes

    def g_batch(self,t,v):
        return self.from_modes(self.modal_model.g_batch(t,self.to_modes(v)))

    def f(self,t,v):
        return self.from_modes(self.modal_model.f(t,self.to_modes(v)))

    def solve_stage(self,t,rhs,shift,guess,counters):
        return self.from_modes(self.modal_model.solve_stage(
            t,self.to_modes(rhs),shift,self.to_modes(guess),counters))


def trajectory_reference(grid, n):
    with mp.workdps(68):
        d,den,nodes,inv=weight_data()
        h=mp.mpf(1)/n
        eig=[0,-16]
        gamma=2*d
        beta=(1-d)/2

        def g(t,v):
            a,b = v[0]-mp.sin(t),v[1]-mp.exp(-t)
            return mp.matrix([mp.cos(t)+mp.sin(a+b),15*mp.exp(-t)+mp.sin(2*a-b)])

        def f(t,v):
            return g(t,v)+mp.matrix([0,-16*v[1]])

        def stage(t,rhs,guess):
            def fun(x,y):
                state=mp.matrix([x,y])
                residual=state-rhs-d*h*f(t,state)
                return tuple(residual)
            return mp.findroot(fun,tuple(guess))

        def pack(theta):
            rr,ww=[],[]
            for lam in eig:
                scalar,mom=moments_reference(h*lam,theta,d,den)
                rr.append(scalar)
                ww.append(list(mp.matrix([mom])*inv))
            return rr,ww

        packed=[pack(s) for s in nodes]
        all_values=[]
        y=mp.matrix([0,1])
        for step in range(n):
            t=step*h
            f0=f(t,y)
            ya=stage(t+gamma*h,y+d*h*f0,y)
            yb=stage(t+h,y+h*beta*(f0+f(t+gamma*h,ya)),ya)
            values=[((s-1)*(s-gamma)/gamma)*y + s*(s-1)/(gamma*(gamma-1))*ya
                    + s*(s-gamma)/(1-gamma)*yb for s in nodes]
            for _ in range(4):
                gg=[g(t+s*h,u) for s,u in zip(nodes,values)]
                def apply(spec):
                    r,w=spec
                    return mp.matrix([r[k]*y[k]+h*sum(a*u[k] for a,u in zip(w[k],gg))
                                      for k in range(2)])
                values=[apply(coeffs) for coeffs in packed]
            for time in grid:
                if int(min(float(time)*n,n-1))==step:
                    theta=mp.mpf(float(time))*n-step
                    all_values.append([float(v) for v in apply(pack(theta))])
            y=values[-1]
        return np.array(all_values)


def main():
    data=weights_check()
    grid=np.unique(np.r_[np.linspace(0.,1.,19),np.arange(5)/4])
    model=Prepared()
    num,counts=rt.solve_rational(rt.RationalPlan(model,4,0.,1.,grid),[0.,1.])
    oracle=trajectory_reference(grid,4)
    error=float(np.max(abs(num-oracle)))
    assert error < 1e-13
    stored=np.isin(grid,np.arange(5)/4)
    exact=np.stack([np.sin(grid),np.exp(-grid)],axis=1)
    nodal_error=float(np.max(abs(num[stored]-exact[stored])))
    # Value from the separate 52-decimal run delivered in the preceding phase.
    assert abs(nodal_error-1.6004594e-7)<1e-14
    sine=SineCoordinates()
    sine_values,_=rt.solve_rational(rt.RationalPlan(sine,4,0.,1.,grid),
                                    sine.from_modes(np.array([0.,1.])))
    sine_error=float(np.max(abs(sine.to_modes(sine_values)-oracle)))
    assert sine_error<1e-13
    data.update(max_dense_error_against_mpmath=error,
                max_dense_error_in_sine_basis=sine_error,
                prepared_nodal_error_at_four_steps=nodal_error,
                model_calls=counts)
    Path(__file__).with_name("kernel_validation.json").write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data,indent=2))


if __name__=="__main__":
    main()
