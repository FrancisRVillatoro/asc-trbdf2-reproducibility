"""Exact algebra certificates for the TR-BDF2 Hermite lift and jet redistribution."""
from pathlib import Path
import json
import itertools
import sympy as s

def equal(a, b):
    return s.simplify(a-b) == 0

theta, xi, h = s.symbols("theta xi h", real=True)
d = 1 - 1/s.sqrt(2)
gamma = 2*d
alpha = gamma*(2-gamma)
v, w = theta*(1-theta), theta*(2-theta)
lag_stage = theta*(theta-1)/(gamma*(gamma-1))
lag_end = theta*(theta-gamma)/(1-gamma)
assert equal(alpha*d*lag_stage, v)
assert equal(alpha*lag_stage+lag_end, w)

# Order-three coefficients of f''(f,f), f'f'f in the autonomous extension
# (t,u)'=(1,f). After subtraction of the exact 1/6 coefficients they coincide.
b = (1-d)/2
tableau=s.Matrix([[0,0,0],[d,d,0],[b,b,d]])
abscissae=tableau*s.ones(3,1)
weights=tableau[-1,:]
kappa=(3*s.sqrt(2)-4)/6
assert equal((weights*abscissae.applyfunc(lambda c:c*c))[0]/2-s.Rational(1,6),kappa)
assert equal((weights*tableau*abscissae)[0]-s.Rational(1,6),kappa)

# Peano kernel moments for degree<=9. Split at theta to handle its positive part.
for r in range(10):
    predicted=theta**r - (1-w)*(1 if r==0 else 0) - w + r*v
    if r < 3:
        assert equal(predicted,0)
        continue
    third = r*(r-1)*(r-2)*xi**(r-3)
    integral = (s.integrate((theta-xi)**2*third,(xi,0,theta))
              + s.integrate((-w*(1-xi)**2+2*v*(1-xi))*third,(xi,0,1)))/2
    assert equal(predicted,integral)

# The block redistributions do not rely on commuting L1,L2,L3.
# Enumerate ordered compositions of degrees, operate in a noncommutative algebra.
L1,L2,L3=s.symbols("L1 L2 L3",commutative=False)
S3,S4,S5,S6=s.symbols("S3 S4 S5 S6",commutative=False)
L=[None,L1,L2,L3]
S=[None,None,None,S3,S4,S5,S6]
operator=sum(h**r*L[r] for r in range(1,4))
seed=sum(h**r*S[r] for r in range(3,7))
def trunc(poly):
    return sum(h**r*poly.expand().coeff(h,r) for r in range(3,7))
powers=[seed]
for k in range(4):
    powers.append(trunc(operator*powers[-1]))

def compositions_restricted(length, total):
    return (p for p in itertools.product(range(1,4),repeat=length) if sum(p)==total)

def comb(k,n):
    ans=s.Integer(0)
    for seed_deg in range(3,n+1):
        for comp in compositions_restricted(k,n-seed_deg):
            ans += s.prod([L[j] for j in comp])*S[seed_deg]
    return ans

increments=[(powers[k]-powers[k+1]).expand() for k in range(4)]
for k, inc in enumerate(increments):
    for n in range(3,7):
        expected=comb(k,n)-comb(k+1,n)
        assert (inc.coeff(h,n)-expected).expand()==0
assert powers[-1]==0
assert (sum(increments)-seed).expand()==0

# Leading second sweep = h^4 g_u (int(-w F2) + int(Hermite kernel q3)).
G3=(theta**3-w+3*v)/s.factorial(3)
partial=s.integrate(-w*kappa+G3,(theta,0,1))
assert equal(partial,s.Rational(1,72)-2*kappa/3)
constants = [s.simplify(s.integrate((1-theta)**k*(-w*kappa+G3),(theta,0,1))/s.factorial(k)) for k in range(3)]
assert all(equal(a,b) for a,b in zip(constants,[s.Rational(11,24)-s.sqrt(2)/3,s.Rational(7,40)-s.sqrt(2)/8,s.Rational(17,360)-s.sqrt(2)/30]))
cert={
    "three_leading_raw_higher_sweep_coefficients":[str(v) for v in constants],
    "tr_bdf2_F2_over_q3": str(kappa),
    "stage_hermite_formula":True,
    "Peano_kernel_monomials":list(range(10)),
    "noncommuting_triangular_jet_entries":16,
    "triangular_sums_telescope":True,
    "delta2_leading_coefficient_multiplying_(f_u-A)q3":str(s.simplify(partial)),
    "checks":"exact"
}
path=Path(__file__).with_suffix(".json")
path.write_text(json.dumps(cert,ensure_ascii=False,indent=2)+"\n")
print(json.dumps(cert,ensure_ascii=False,indent=2))
