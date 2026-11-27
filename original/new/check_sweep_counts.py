"""Exact Taylor-series check of sharp sweep counts on two scalar linear IVPs.

Taylor coefficients are in Q(sqrt(2)).  The step is evaluated from its
two implicit TR equations, dense Hermite predictor and rational stage rows.
"""
import json
from math import factorial
from pathlib import Path
import sympy as sp

field = sp.QQ.algebraic_field(sp.sqrt(2))
zero, one = field.zero, field.one
d = field.from_sympy(1 - sp.sqrt(2)/2)
gamma, beta = 2*d, (one-d)/2
nodes = [field(i)/6 for i in range(7)]
degree = 6


def series(coeffs, n=degree):
    return list(coeffs[:n+1]) + [zero]*max(0, n+1-len(coeffs))


def plus(a,b):
    return [x+y for x,y in zip(a,b)]


def scale(a,v):
    return [x*v for x in a]


def product(a,b):
    return [sum((a[j]*b[k-j] for j in range(k+1)), zero) for k in range(len(a))]


def quotient(a,b):
    result = []
    for k, value in enumerate(a):
        result.append((value - sum((b[j]*result[k-j] for j in range(1,k+1)),zero))/b[0])
    return result


def htimes(a):
    return [zero]+a[:-1]


def cardinal(j):
    poly = [one]
    for i,c in enumerate(nodes):
        if i == j:
            continue
        factor = one/(nodes[j]-c)
        poly = [factor*((poly[k-1] if k else zero)-(c*poly[k] if k<len(poly) else zero))
                for k in range(len(poly)+1)]
    return poly


den = product(series([one,-2*one/3,one/5,-one/30,one/360]),
              series([one,-2*d,d*d]))
cards = [cardinal(j) for j in range(7)]


def rational_row(theta,B):
    # The extra Taylor powers permit division by z**(k+1) up to k=6.
    n = degree + 7
    top = product(den, [theta**k/factorial(k) for k in range(degree+1)])
    expansion = quotient(series(top,n), series(den,n))
    rb = [expansion[k]*B**k for k in range(degree+1)]
    weights = [[sum((card[k]*factorial(k)*expansion[k+m+1] for k in range(7)),zero)*B**m
                for m in range(degree+1)] for card in cards]
    return rb,weights


def exact(a,slope):
    # y'=(a+slope*t)y, y(0)=1.
    c=[one,a]
    for k in range(1,degree):
        c.append((a*c[k]+slope*c[k-1])/(k+1))
    return c


def scalar_step(a,slope,B,sweeps):
    # y'=(a+slope*t)y with split remainder (a+slope*t-B)y.
    ident = series([one])
    y0 = ident
    mid_field = series([a,slope*gamma])
    end_field = series([a,slope])
    mid = quotient(plus(y0,htimes(scale(y0,d*a))),plus(ident,htimes(scale(mid_field,-d))))
    end_rhs = plus(y0,htimes(scale(plus(scale(y0,a),product(mid_field,mid)),beta)))
    end = quotient(end_rhs,plus(ident,htimes(scale(end_field,-d))))
    stages=[]
    for s in nodes:
        w,v=s*(2-s),s*(1-s)
        stages.append(plus(plus(scale(y0,1-w),scale(end,w)),htimes(scale(product(end_field,end),-v))))
    rows = [rational_row(s,B) for s in nodes]
    for _ in range(sweeps):
        source=[product(series([a-B,slope*s]),u) for s,u in zip(nodes,stages)]
        updated=[]
        for base,weights in rows:
            for W,value in zip(weights,source):
                base=plus(base,htimes(product(W,value)))
            updated.append(base)
        stages=updated
    return stages[-1]


def as_text(v):
    return str(field.to_sympy(v))


def main():
    sqrt2=field.from_sympy(sp.sqrt(2))
    alpha4=17*one/360-sqrt2/30
    eta=17*one/60-5*sqrt2/24
    report=[]
    for a,slope,B,n,k,value in [(one,zero,zero,3,6,alpha4),
                               (one,zero,zero,4,7,None),
                               (one,one,one,1,5,4*eta),
                               (field(2),one,field(2),1,5,14*eta),
                               (one,one,one,2,7,None)]:
        step=scalar_step(a,slope,B,n)
        residual=[e-s for e,s in zip(exact(a,slope),step)]
        assert all(v==zero for v in residual[:k])
        if value is not None:
            assert residual[k]==value and value!=zero
        report.append(dict(a=as_text(a),slope=as_text(slope),B=as_text(B),
                           sweeps=n,degree_verified=degree,
                           exact_minus_numerical=[as_text(x) for x in residual]))
    dest=Path(__file__).with_suffix(".json")
    dest.write_text(json.dumps(report,indent=2)+"\n")
    print(dest.name, "verified five series through degree six")


if __name__=="__main__":
    main()
