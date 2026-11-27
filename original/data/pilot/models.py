"""Common physical RHS/Jacobians and diagonalizations for the cost pilot."""
import numpy as np
from scipy.fft import dst
from scipy.linalg import solve_banded
from scipy.sparse import diags


class PhysicalModel:
    t0 = 0.0
    T = 1.0

    def solve_stage(self, t, rhs, shift, guess, counters):
        u = guess.copy()
        for i in range(12):
            f = self.f(t, u)
            counters["f"] += 1
            residual = u - rhs - shift * f
            if np.linalg.norm(residual, ord=np.inf) <= 3.e-15*(1 + np.max(np.abs(u)) + np.max(np.abs(rhs))):
                return u
            change = self.solve_linear(t,u,residual,shift)
            counters["jacobian"] += 1
            counters["newton_iterations"] += 1
            counters["linear_solves"] += 1
            u -= change
            if np.max(np.abs(change)) <= 4*np.finfo(float).eps*(1 + np.max(np.abs(u))):
                counters["roundoff_stops"] += 1
                return u
        raise RuntimeError("Newton limit exceeded")


class ReactionDiffusion(PhysicalModel):
    def __init__(self, n, manufactured):
        self.dimension = n
        self.manufactured = manufactured
        self.diffusion = .1 if manufactured else .03
        self.react = 1. if manufactured else 4.
        dx = 1/(n+1)
        self.off = self.diffusion/dx**2
        k = np.arange(1,n+1)
        x = k*dx
        self.eig = -4*self.off*np.sin(k*np.pi/(2*(n+1)))**2
        self.s1, self.s2 = np.sin(np.pi*x), np.sin(2*np.pi*x)
        self.y0 = self.s1 + .1*self.s2 if manufactured else .72*self.s1 + .22*np.sin(5*np.pi*x) - .06*np.sin(11*np.pi*x)
        self.name = ('RD' if manufactured else 'AllenCahn')+str(n)
        self.sparse_A = diags([np.full(n-1,self.off),np.full(n,-2*self.off),np.full(n-1,self.off)],[-1,0,1],format='csc')
        self.diagonal_pos = np.array([self.sparse_A.indptr[i]+np.flatnonzero(self.sparse_A.indices[self.sparse_A.indptr[i]:self.sparse_A.indptr[i+1]]==i)[0] for i in range(n)])
        self.banded = np.zeros((3,n))
        self.banded[0,1:] = self.banded[2,:-1] = self.off

    def to_modes(self, y):
        return dst(y,type=1,norm='ortho',axis=-1)
    from_modes = to_modes

    def q_data(self,t):
        t = np.asarray(t)[...,None]
        s1 = (1+.2*np.sin(t))*self.s1
        s2 = (.1*np.cos(2*t))*self.s2
        q = s1+s2
        qp = .2*np.cos(t)*self.s1 - .2*np.sin(2*t)*self.s2
        aq = self.eig[0]*s1 + self.eig[1]*s2
        return q,qp,aq

    def exact(self,t): return self.q_data(t)[0]

    def apply_phys(self,y):
        out = -2*y
        out[...,1:] += y[...,:-1]
        out[...,:-1] += y[...,1:]
        return out*self.off

    def f(self,t,u):
        if self.manufactured:
            q,qp,_ = self.q_data(t)
            e = u-q
            return self.apply_phys(e) + qp + self.react*e*(1-u*u-u*q-q*q)
        return self.apply_phys(u) + self.react*u*(1-u*u)

    def g(self,t,u):
        if self.manufactured:
            q,qp,aq = self.q_data(t)
            return qp - aq + self.react*(u-q)*(1-u*u-u*q-q*q)
        return self.react*u*(1-u*u)
    g_batch = g

    def jac(self,t,u):
        jac = self.sparse_A.copy()
        jac.data[self.diagonal_pos] += self.react*(1-3*u*u)
        return jac

    def solve_linear(self,t,u,r,shift):
        banded = -shift*self.banded
        banded[1,:] = 1+2*shift*self.off-shift*self.react*(1-3*u*u)
        return solve_banded((1,1),banded,r,overwrite_ab=True,check_finite=False)


class Coupled(PhysicalModel):
    name = 'coupled'
    dimension = 2
    def __init__(self):
        self.lam = -1000.
        self.eig = np.array([0.,self.lam])
        self.y0 = np.array([0.,1.])
    def to_modes(self,y): return y
    from_modes = to_modes

    def exact(self,t):
        return np.stack([np.sin(t),np.exp(-np.asarray(t))],axis=-1)

    def f(self,t,u):
        s,e = np.sin(t),np.exp(-np.asarray(t))
        ex,ey = u[...,0]-s,u[...,1]-e
        return np.stack([np.cos(t)+np.sin(ex+ey),-e+self.lam*ey+np.sin(2*ex-ey)],axis=-1)

    def g(self,t,u):
        s,e = np.sin(t),np.exp(-np.asarray(t))
        ex,ey = u[...,0]-s,u[...,1]-e
        return np.stack([np.cos(t)+np.sin(ex+ey),-(1+self.lam)*e+np.sin(2*ex-ey)],axis=-1)
    g_batch = g

    def jac(self,t,u):
        ex,ey = u-self.exact(t)
        a,b = np.cos(ex+ey),np.cos(2*ex-ey)
        return np.array([[a,a],[2*b,self.lam-b]])

    def solve_linear(self,t,u,r,shift):
        j = self.jac(t,u)
        a,b = 1-shift*j[0,0], -shift*j[0,1]
        c,d = -shift*j[1,0],1-shift*j[1,1]
        return np.array([d*r[0]-b*r[1],a*r[1]-c*r[0]])/(a*d-b*c)


def build_cases():
    return [Coupled(), ReactionDiffusion(32,True), ReactionDiffusion(128,True), ReactionDiffusion(96,False)]
