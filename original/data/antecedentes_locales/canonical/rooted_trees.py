#!/usr/bin/env python3
"""Exact rooted-tree certificate for classical restarted ASC6 on TR-BDF2.

Coefficients multiply unnormalised elementary differentials F(tau).
Every rooted tree through order six is retained; arithmetic is Q(sqrt(2)).
This is the UNFILTERED, restarted correction method. It is not a claim of
stiff uniform order or an inverse-modified-RHS implementation.
"""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import itertools, math, json
import sympy as sp

K=sp.QQ.algebraic_field(sp.sqrt(2)); ZERO=K.zero; ONE=K.one
SQ=K.from_sympy(sp.sqrt(2)); D=ONE-SQ/2; W=(ONE-D)/2
NMAX=6

@lru_cache(None)
def order(t): return 1+sum(order(c) for c in t)

def key(t): return (order(t),repr(t))
def canonical(children): return tuple(sorted(children,key=key))

def add(*polys):
    out={}
    for p in polys:
        for t,v in p.items():out[t]=out.get(t,ZERO)+v
    return {t:v for t,v in out.items() if v}
def scale(p,a):return {t:v*a for t,v in p.items() if v*a}
def truncate(p,n):return {t:v for t,v in p.items() if order(t)<=n and v}

@lru_cache(None)
def trees(n):
    if n==1:return ((),)
    available=sorted((t for k in range(1,n) for t in trees(k)),key=key)
    out=[]
    def walk(start,left,children):
        if left==0:out.append(tuple(children));return
        for i in range(start,len(available)):
            t=available[i];s=order(t)
            if s>left:break
            walk(i,left-s,children+[t])
    walk(0,n-1,[])
    return tuple(out)

def root_product(polys,limit):
    """Make f^(k)(v1,...,vk), with all k direction polynomials."""
    states={():ONE}
    for p in polys:
        new={}
        for children,a in states.items():
            for t,b in p.items():
                if 1+sum(map(order,children))+order(t)>limit:continue
                c=canonical((*children,t));new[c]=new.get(c,ZERO)+a*b
        states=new
    return states

def shifted_tree(t,V,limit=NMAX):
    """F(t)(y+V); h grading is inferred from final and original tree orders.

    Expand each original child at y+V and the root derivative via Taylor.
    Unlike repeated directional differentiation, inserted V factors are held
    fixed in this Taylor expansion.
    """
    child_polys=[shifted_tree(c,V,limit-1) for c in t]
    out={}
    for r in range(limit-order(t)+1):
        part=root_product(child_polys+[V]*r,limit)
        out=add(out,scale(part,K.convert(sp.Rational(1,math.factorial(r)))))
    return out

def h_jac_times(V,U,limit=NMAX):
    out={}
    for r in range(limit):
        out=add(out,scale(root_product([U]+[V]*r,limit),K.convert(sp.Rational(1,math.factorial(r)))))
    return out

def eval_source(sources,V,limit=NMAX):
    out={}
    for source in sources.values():
        for t,v in source.items():out=add(out,scale(shifted_tree(t,V,limit),v))
    return out

def base_stages(limit=NMAX):
    f0={():ONE};vg={};v1={}
    for _ in range(limit):vg=truncate(scale(add(f0,shifted_tree((),vg,limit)),D),limit)
    fg=shifted_tree((),vg,limit)
    for _ in range(limit):v1=truncate(add(scale(add(f0,fg),W),scale(shifted_tree((),v1,limit),D)),limit)
    return vg,v1

def corrected_map(sources,limit=NMAX):
    vg,v1=base_stages(limit);s0=eval_source(sources,{},limit)
    sg=eval_source(sources,vg,limit);s1=eval_source(sources,v1,limit)
    wg={};w1={}
    for _ in range(limit):wg=truncate(scale(add(h_jac_times(vg,wg,limit),scale(add(s0,sg),-ONE)),D),limit)
    explicit=scale(add(h_jac_times(vg,wg,limit),scale(add(s0,sg),-ONE)),W)
    for _ in range(limit):w1=truncate(add(explicit,scale(add(h_jac_times(v1,w1,limit),scale(s1,-ONE)),D)),limit)
    return add(v1,w1)

@lru_cache(None)
def graft(t,s):
    """D F(t)[F(s)] as a tree polynomial, with multiplicities."""
    out={canonical((*t,s)):1}
    for i,c in enumerate(t):
        for replacement,m in graft(c,s).items():
            child=list(t);child[i]=replacement;new=canonical(child)
            out[new]=out.get(new,0)+m
    return out

def directional(v,w,limit=NMAX):
    out={}
    for t,a in v.items():
        for s,b in w.items():
            if order(t)+order(s)>limit:continue
            for u,m in graft(t,s).items():out[u]=out.get(u,ZERO)+a*b*m
    return {t:v for t,v in out.items() if v}

def freeze_tree(t):return (False,tuple(freeze_tree(c) for c in t))
def unfreeze_tree(t):return canonical(unfreeze_tree(c) for c in t[1])
def frozen_key(t):return repr(t)
def frozen_attach(t,s):
    """Differentiate original vertices only; inserted directions stay fixed."""
    flag,children=t
    if flag:return {}
    out={(False,tuple(sorted((*children,(True,freeze_tree(s)[1])),key=frozen_key))):1}
    for i,c in enumerate(children):
        for replacement,m in frozen_attach(c,s).items():
            updated=list(children);updated[i]=replacement
            new=(False,tuple(sorted(updated,key=frozen_key)))
            out[new]=out.get(new,0)+m
    return out

@lru_cache(None)
def higher_frechet(t,directions):
    states={freeze_tree(t):1}
    for s in directions:
        new={}
        for state,a in states.items():
            for u,b in frozen_attach(state,s).items():new[u]=new.get(u,0)+a*b
        states=new
    out={}
    for state,a in states.items():
        u=unfreeze_tree(state);out[u]=out.get(u,0)+a
    return out

def field_variation_tree(t,S):
    """Gâteaux variation of F_f(t) under f -> f+epsilon*S, S fixed."""
    out={}
    for s,a in S.items():
        for u,m in higher_frechet(s,t).items():out[u]=out.get(u,ZERO)+a*m
    for i,c in enumerate(t):
        for replacement,a in field_variation_tree(c,S).items():
            children=list(t);children[i]=replacement;u=canonical(children)
            out[u]=out.get(u,ZERO)+a
    return out

def field_variation(M,S):
    out={}
    for t,a in M.items():out=add(out,scale(field_variation_tree(t,S),a))
    return out

def flow_map(g,limit=NMAX):
    # g stores h^(order(t)-1) F(t). At Lie iteration k the explicit h^k
    # combines with the k field weights: every resulting tree t has total
    # power h^order(t). Hence order(t) alone is the complete grading here.
    v=dict(g);out={}
    for k in range(1,limit+1):
        for t,a in v.items():
            if order(t)<=limit:out[t]=out.get(t,ZERO)+a/K.convert(math.factorial(k))
        v=directional(v,g,limit)
    return out

def expression(v):return str(sp.simplify(K.to_sympy(v)))
def tree_string(t):return 'o' if not t else '['+','.join(map(tree_string,t))+']'
def record(poly):return [{'tree':tree_string(t),'order':order(t),'coefficient':expression(v),'decimal':str(sp.N(K.to_sympy(v),40))} for t,v in sorted(poly.items(),key=lambda tv:key(tv[0]))]

@lru_cache(None)
def symmetry(t):
    return math.prod(symmetry(c) for c in t)*math.prod(math.factorial(m) for m in Counter(t).values())
@lru_cache(None)
def density(t):return order(t)*math.prod(density(c) for c in t)

def independent_rk_coefficients():
    A=((ZERO,ZERO,ZERO),(D,D,ZERO),(W,W,D));b=(W,W,D)
    @lru_cache(None)
    def phi(i,t):
        val=ONE
        for c in t:val*=sum((A[i][j]*phi(j,c) for j in range(3)),ZERO)
        return val
    return {t:sum((b[i]*phi(i,t) for i in range(3)),ZERO)/K.convert(symmetry(t)) for n in range(1,NMAX+1) for t in trees(n)}

