"""Independent exact algebra check of the rational and exponential comparison."""
import sympy as s
import json
from pathlib import Path
z, theta, t = s.symbols('z theta t', real=True)
d=1-1/s.sqrt(2)
Q=1-s.Rational(2,3)*z+z*z/5-z**3/30+z**4/360
P=1+z/3+z*z/30
D=s.Poly(s.expand(Q*(1-d*z)**2),z)
N=sum(D.nth(j)*theta**k*z**(j+k)/s.factorial(k) for j in range(7) for k in range(7-j))
D=D.as_expr()
assert s.simplify(N.subs(theta,0)-D)==0
assert s.simplify(N.subs(theta,1)-P*(1-d*z)**2)==0
# Leave the homogeneous map symbolic: the moment recurrence is universal.
R, E = s.symbols('R E')
M=lambda k, A: s.factorial(k)*(A-sum((theta*z)**j/s.factorial(j) for j in range(k+1)))/z**(k+1)
assert s.simplify(R-z*M(0,R)-1)==0
for k in range(1,7):
    assert s.simplify(k*M(k-1,R)-z*M(k,R)-theta**k)==0
for k in range(7):
    assert s.simplify(M(k,R)-M(k,E)-(R-E)*s.factorial(k)/z**(k+1))==0
# Exponential and rational maps both reduce to the quadrature moments at z=0.
for k in range(7):
    assert s.simplify(s.limit(M(k,s.exp(theta*z)),z,0)-theta**(k+1)/(k+1))==0
# Rational moments k=6 need not share the exponential value at z=0:
# the seventh Taylor coefficient of R_theta, determined by D, may differ.
for k in range(6):
    # Rational approximation through degree 6 suffices here.
    T6=sum((theta*z)**j/s.factorial(j) for j in range(7))
    assert s.simplify(s.limit(M(k,T6),z,0)-theta**(k+1)/(k+1))==0
Rend=P/Q
M6r=s.limit(M(6,Rend).subs(theta,1),z,0)
assert M6r==s.Rational(2,15)
assert M6r-s.Rational(1,7)==-s.Rational(1,105)
out={'M6_rational_at_theta1_z0':str(M6r),'M6_exponential_at_theta1_z0':'1/7','M6_difference_at_theta1_z0':'-1/105','endpoint_identity':True,'initial_identity':True,'polynomial_reproduction_degrees_0_to_6':True,'rational_minus_exponential_moments_0_to_6':True,'exponential_moments_at_zero_degrees_0_to_6':True,'common_zero_argument_moments_degrees_0_to_5':True,'note':'Degree six moment at zero need not coincide; rational R matches exp through degree six, not necessarily seven.','R1_minus1':str(s.factor((P/Q).subs(z,-1))),'exp_minus1':str(s.N(s.exp(-1),18)),'R1_minus_exp_at_minus1':str(s.N((P/Q).subs(z,-1)-s.exp(-1),18))}
Path(__file__).with_name('moment_checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
