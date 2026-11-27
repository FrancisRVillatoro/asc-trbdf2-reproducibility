"""Exact split elementary differentials, up to six vertices, for the four sweeps.

A tree is ("A", children) or ("g", children).  The elementary differential
for an A leaf is A*y, and for an A vertex with one child it is A applied to
the child. g vertices admit arbitrary arity. No commutations are imposed.
Coefficients multiply raw elementary differentials (they include symmetry).
"""
import json
import math
from collections import Counter
from functools import lru_cache
from fractions import Fraction as F
from pathlib import Path
import sympy as sp

# Minimal exact arithmetic in Q(sqrt(2)). A pair denotes a+b*sqrt(2).
ZERO = (F(0), F(0))
ONE = (F(1), F(0))
def scalar(a):
    return F(a), F(0)
def add(a,b):
    return (a[0]+b[0],a[1]+b[1])
def neg(a):
    return (-a[0],-a[1])
def sub(a,b):
    return add(a,neg(b))
@lru_cache(None)
def mul(a,b):
    return (a[0]*b[0]+2*a[1]*b[1],a[0]*b[1]+a[1]*b[0])
def scale(a,k):
    return (a[0]*k,a[1]*k)
def sums(seq):
    return sum_pairs(tuple(seq))
@lru_cache(None)
def sum_pairs(seq):
    return sum((p[0] for p in seq),F(0)),sum((p[1] for p in seq),F(0))
def prod(seq):
    out=ONE
    for x in seq: out=mul(out,x)
    return out
def inv(x):
    n=x[0]**2-2*x[1]**2
    return (x[0]/n,-x[1]/n)

d=(F(1),F(-1,2))
gamma=scale(d,2)
w=scale(sub(ONE,d),F(1,2))
N=6
nodes=[F(j,6) for j in range(7)]
@lru_cache(None)
def size(t):
    return 1+sum(size(c) for c in t[1])
@lru_cache(None)
def sym_factor(t):
    return math.prod(math.factorial(k) for k in Counter(t[1]).values())
@lru_cache(None)
def exact_coeff(t):
    return F(math.prod(exact_coeff(c) for c in t[1]),size(t)*sym_factor(t))
def admissible():
    levels=[[],[('A',()),('g',())]]
    for n in range(2,N+1):
        smaller=sum(levels,[])
        def multisets(remaining,start,children):
            if remaining==0:
                yield tuple(children)
                return
            for i in range(start,len(smaller)):
                s=size(smaller[i])
                if s>remaining: break
                yield from multisets(remaining-s,i,children+[smaller[i]])
        level=[('g',c) for c in multisets(n-1,0,[])]
        level.extend(('A',(t,)) for t in levels[n-1])
        levels.append(level)
    return levels

def elementary(given,t):
    return scale(prod(given[c] for c in t[1]),F(1,sym_factor(t)))

def seed(trees):
    yg, yu = {},{}
    for t in trees:
        start=ZERO if t[1] else ONE
        first=add(start,elementary(yg,t))
        yg[t]=mul(d,first)
        yu[t]=add(mul(w,first),mul(d,elementary(yu,t)))
    stages=[]
    for c in map(scalar,nodes):
        lg=mul(mul(c,sub(c,ONE)),inv(mul(gamma,sub(gamma,ONE))))
        le=mul(mul(c,sub(c,gamma)),inv(sub(ONE,gamma)))
        stages.append({t:add(mul(lg,yg[t]),mul(le,yu[t])) for t in trees})
    return stages

def weight_tables():
    # Build exact series of the published rational functions, including terms
    # above degree six: individual weights need R through degree 12.
    q=list(map(scalar,[1,-F(2,3),F(1,5),-F(1,30),F(1,360)]))
    tr=[ONE,scale(d,-2),mul(d,d)]
    den=[sums(mul(q[i],tr[k-i]) for i in range(5) if 0<=k-i<len(tr)) for k in range(7)]
    v=sp.Matrix([[sp.Rational(x.numerator,x.denominator)**k for k in range(7)] for x in nodes]).inv()
    coeff=[[F(v[k,j]) for j in range(7)] for k in range(7)]
    rational={};volterra={}
    for i,theta in enumerate(nodes):
        R=[]
        for k in range(13):
            num=sums(scale(den[j],theta**(k-j)/math.factorial(k-j)) for j in range(k+1)) if k<=6 else ZERO
            R.append(sub(num,sums(mul(den[j],R[k-j]) for j in range(1,min(k,6)+1))))
        for r in range(6):
            # [z^r]M_k = k! [z^(r+k+1)]R, valid for all r>=0.
            rational[i,r]=[sums(scale(R[r+k+1],math.factorial(k)*coeff[k][j]) for k in range(7)) for j in range(7)]
            volterra[i,r]=[sum(coeff[k][j]*theta**(k+r+1)*math.factorial(k)/math.factorial(k+r+1)
                                 for k in range(7)) for j in range(7)]
    return rational,volterra

def strip(t):
    r=0
    while t[0]=='A':
        r+=1
        if not t[1]:return r,None
        t=t[1][0]
    return r,t

def direct_sweep(trees,stages,rational):
    result=[{} for _ in nodes]
    for t in trees:
        r,tail=strip(t)
        if tail is None:
            for i,x in enumerate(nodes):result[i][t]=scalar(x**r/math.factorial(r))
        else:
            source=[elementary(v,tail) for v in stages]
            for i in range(len(nodes)):
                result[i][t]=sums(mul(a,b) for a,b in zip(rational[i,r],source))
    return result

def linearized_g(t,exact,error):
    children=t[1]
    return scale(sums(mul(error[child],prod(exact[c] for j,c in enumerate(children) if i!=j))
                      for i,child in enumerate(children)),F(1,sym_factor(t)))

def linearized_propagation(trees,exact,error,volterra):
    new=[{} for _ in nodes]
    for t in trees:
        r,tail=strip(t)
        if tail is None:
            for stage in new:stage[t]=ZERO
            continue
        values=[linearized_g(tail,u,e) for u,e in zip(exact,error)]
        for i in range(len(nodes)):
            new[i][t]=sums(scale(a,b) for a,b in zip(values,volterra[i,r]))
    return new

def main():
    levels=admissible()
    trees=sum(levels,[])
    true=[{t:scalar(exact_coeff(t)*x**size(t)) for t in trees} for x in nodes]
    stages=seed(trees)
    rational,volterra=weight_tables()
    difference=lambda a,b:[{t:sub(u[t],v[t]) for t in trees} for u,v in zip(a,b)]
    error=difference(true,stages)
    rows=[]
    for k in range(1,5):
        direct=direct_sweep(trees,stages,rational)
        predicted=linearized_propagation(trees,true,error,volterra)
        assert predicted==difference(true,direct)
        assert difference(direct,stages)==difference(error,predicted)
        leading=[n for n in range(1,7) if any(predicted[i][t]!=ZERO for t in levels[n] for i in range(7))]
        rows.append({'sweep':k,'first_nonzero_stage_error_through_degree_six':min(leading) if leading else None,
                     'stage_and_increment_identities':True})
        error,stages=predicted,direct
    assert all(v==ZERO for s in error for v in s.values())
    record={'field':'Q(sqrt(2))','trees_by_order':[len(x) for x in levels[1:]],
            'trees_total':len(trees),'nodes':len(nodes),'noncommuting_split':True,
            'sweeps':rows,'last_jet_exact':True}
    Path(__file__).with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record))
if __name__=='__main__':main()
