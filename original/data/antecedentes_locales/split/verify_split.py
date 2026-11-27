"""Exact, independent scalar-linear checks for the four rational sweeps.

The analytic path integrates the TR predictor error by Volterra convolutions.
The check constructs all seven rational weights directly in Q(sqrt(2)) and
applies the four actual discrete stage updates. No floating point is used.
"""
from math import factorial
from pathlib import Path
import json
import sympy as sp

K = sp.QQ.algebraic_field(sp.sqrt(2))
def q(value):
    return K.from_sympy(sp.sympify(value))
def expr(value):
    return K.to_sympy(value)
d = q(1-sp.sqrt(2)/2)
gamma = 2*d
zero, one = K.zero, K.one
a,b = sp.symbols('a b')  # a is the coefficient in A, b belongs to g
s = a+b
nodes = [q(sp.Rational(i,6)) for i in range(7)]

def lagrange_basis(nodes):
    basis = []
    for i, x in enumerate(nodes):
        coeff = [one]
        for j, y in enumerate(nodes):
            if j == i:
                continue
            new = [zero]*(len(coeff)+1)
            for degree, item in enumerate(coeff):
                new[degree] -= y * item / (x-y)
                new[degree+1] += item / (x-y)
            coeff = new
        basis.append(coeff)
    return basis

basis = lagrange_basis(nodes)
seed_basis = lagrange_basis([zero,gamma,one])
def poly_at(p,x):
    return sum((c*x**j for j,c in enumerate(p)),zero)

def seed_poly(n):
    coeffs = ((one if n == 0 else zero),
              (one if n == 0 else 2*d**n),
              (one if n == 0 else d**(n-1)*(n-(n-1)*d)))
    return [sum((cj*kj[t] for cj,kj in zip(coeffs,seed_basis)),zero)
            for t in range(3)]

def seed_error_poly(n):
    seed = seed_poly(n)
    error = [zero]*(max(n,2)+1)
    error[n] = one/factorial(n)
    for j,c in enumerate(seed):
        error[j] -= c
    return error

def beta_moment(p,k,r):
    # Coefficient of (a h)^r for k iterated exponential Volterra integrals.
    # The combined kernel is exp(a h(1-t)) (1-t)^(k-1)/(k-1)!.
    return sum((c*factorial(j)*factorial(k-1+r)
                / (factorial(j+k+r)*factorial(k-1)*factorial(r))
                for j,c in enumerate(p)),zero)

def simplex_err(k,n):
    if n < 3+k:
        return sp.S.Zero
    if k == 0:
        return expr(poly_at(seed_error_poly(n),one))*s**n
    return b**k*sum(expr(beta_moment(seed_error_poly(m),k,n-k-m))
                    *s**m*a**(n-k-m) for m in range(3,n-k+1))

# Powers h^3,...,h^6 only; powers 0,1,2 vanish in every increment.
formal = [[sp.factor(simplex_err(k-1,n)-simplex_err(k,n),
                     extension=sp.sqrt(2)) for n in range(3,7)]
          for k in range(1,5)]

def build_template(theta):
    # Direct series of R_theta(z) through z^12 and W_theta,j through z^5.
    # Additional R coefficients are necessary because W uses divided differences at z=0.
    Q = [one,-q(2)/3,one/5,-one/30,one/360]
    denom = [zero]*7
    for j,c in enumerate(Q):
        for k,sk in enumerate([one,-2*d,d*d]):
            denom[j+k] += c*sk
    rv = []
    for n in range(13):
        if n <= 6:
            rv.append(theta**n/factorial(n))
        else:
            rv.append(-sum((denom[j]*rv[n-j] for j in range(1,7)),zero))
    # m_0=(R-1)/z; m_k=(k m_(k-1)-theta^k)/z.
    moments = [[rv[n+1] for n in range(12)]]
    for k in range(1,7):
        prev = moments[-1]
        assert k*prev[0] == theta**k
        moments.append([k*v for v in prev[1:]])
    weights = [[sum((basis[j][m]*moments[m][n] for m in range(7)),zero)
                for n in range(6)] for j in range(7)]
    return rv[:7],weights

templates=[build_template(t) for t in nodes]

def independent_method(A,B):
    stages = [[poly_at(seed_poly(n),t)*(A+B)**n for n in range(7)] for t in nodes]
    deltas = []
    for _ in range(4):
        new = []
        for rv,weights in templates:
            row = [rv[n]*A**n for n in range(7)]
            for n in range(1,7):
                row[n] += B*sum((weights[j][r]*A**r*stages[j][n-1-r]
                                 for j in range(7) for r in range(n)),zero)
            new.append(row)
        delta = [x-y for x,y in zip(new[-1],stages[-1])]
        deltas.append(delta)
        stages = new
    return deltas

def compact(k,n):
    lam = sp.Symbol('lam')
    p = sp.Poly(formal[k-1][n-3].subs(a,lam-b), b,lam)
    return [str(sp.simplify(p.coeff_monomial(b**j*lam**(n-j))))
            for j in range(n-2)]

def main():
    # All linear coefficients of degree n are homogeneous in (A,B).
    # At B=1 we evaluate seven distinct A; seven roots certify identity through n=6.
    # Extra split choices check direct assembly at A=0 and B=0 at fixed total lambda.
    points = [(i,1) for i in range(-6,1)] + [(0,-1),(-1,0)]
    for A,B in points:
        got=independent_method(q(A),q(B))
        for k in range(4):
            assert all(t == zero for t in got[k][:3])
            want = [q(formal[k][n].subs({a:A,b:B})) for n in range(4)]
            if got[k][3:] != want:
                raise ArithmeticError(f'Split check failed for {(A,B,k)}')
    for n in range(3,7):
        assert sp.expand(sum(row[n-3] for row in formal)-simplex_err(0,n))==0
    # Canonical local ASC increments on y'=lambda*y. The coefficient
    # of h^(j+1) in C_j is minus the z^(j+1) coefficient in log R_TR.
    c4=(-sp.Rational(17,8)+3*sp.sqrt(2)/2)
    c5=(-sp.Rational(53,10)+15*sp.sqrt(2)/4)
    i1=expr(beta_moment(seed_error_poly(3),1,0))
    i2=expr(beta_moment(seed_error_poly(3),2,0))
    ratio=sp.simplify(-c4/i1)
    mismatch=sp.simplify(i2*ratio**2+c5)
    assert sp.simplify(mismatch-(-3197+2265*sp.sqrt(2))/1960) == 0
    assert q(mismatch) != zero
    data=dict(
        notation='Endpoint increment with y_n=1. a belongs to A, b to g, and s=a+b.',
        method='exact Q(sqrt(2)); independent discrete action on seven distinct slopes plus two endpoint splits',
        homogeneity_certificate='At each degree n<=6 the difference at b=1 is a polynomial in a of degree <=6. All seven distinct tested values vanish.',
        checks_passed=True, checked_points=points,
        no_split_certificate={
            'scope':'Literal continuous restarted ASC mode C_j begins at -F_j h^(j+1).',
            'b_over_total_lambda_forced_by_second_sweep':str(ratio),
            'third_sweep_leading_mismatch_divided_by_total_lambda_to_fifth':str(mismatch),
        },
        coefficients={f'Delta{k}': {f'h^{n}':str(formal[k-1][n-3]) for n in range(3,7)}
                      for k in range(1,5)},
        # Compact basis specifying each nonzero homogeneous degree without
        # expanding the powers of the total lambda = a+b.
        compact_basis='For h^n, entry j multiplies (a+b)^(n-j) b^j; j starts at 0.',
        coefficients_in_total_and_nonlinear={f'Delta{k}':{
          f'h^{n}':compact(k,n) for n in range(3,7)} for k in range(1,5)},
        leading_constants=[str(expr(poly_at(seed_error_poly(3),one)))]
                + [str(expr(beta_moment(seed_error_poly(3),k,0))) for k in range(1,4)],
        A_zero_b_minus_one=[[str(sp.simplify(term.subs({a:0,b:-1}))) for term in row]
                      for row in formal],
        a_minus_one_g_zero=[[str(sp.simplify(term.subs({a:-1,b:0}))) for term in row]
                      for row in formal]
    )
    output=Path(__file__).with_name('split_coefficients.json')
    output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print('Verified all 16 coefficients at 7 distinct slopes and 2 endpoint splits.')
    print('Leading constants: '+', '.join(data['leading_constants']))

if __name__=='__main__':
    main()
