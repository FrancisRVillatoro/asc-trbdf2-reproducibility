#!/usr/bin/env python3
"""Independent symbolic checks derived from the printed equations only."""
import sympy as s
from math import comb
import json
z,b,c,h,t,theta,v,y=s.symbols('z b c h t theta v y', real=True)
d=1-s.sqrt(2)/2; gamma=2*d; a=(1-d)/2
P=1+z/3+z**2/30; Q=1-2*z/3+z**2/5-z**3/30+z**4/360
D=s.expand(Q*(1-d*z)**2)
E=s.factor((a*b*gamma**3/(2*(1-d*b))+3*(a*gamma**2+d)-1)/(1-d*b),extension=s.sqrt(2))
Eref=(1-s.sqrt(2))*(b-4-2*s.sqrt(2))/(b-2-s.sqrt(2))**2
assert s.simplify(E-Eref)==0
assert s.expand((Q.subs(z,s.I*y)*Q.subs(z,-s.I*y)-P.subs(z,s.I*y)*P.subs(z,-s.I*y))-y**8/129600)==0
assert s.expand(s.series(s.exp(z)*Q-P,z,0,7).removeO())==0
poly=360*Q.subs(z,-z); co=s.Poly(poly,z).all_coeffs(); hurwitz=s.Matrix([[co[2*j-i+1] if 0<=2*j-i+1<len(co) else 0 for j in range(4)] for i in range(4)]); dets=[hurwitz[:i,:i].det() for i in range(1,5)];assert dets==[12,624,97920,360*97920]
w=t**2*(t-1)**4
Ja=lambda a:s.expand(sum(s.diff(w,t,k).subs(t,a)*z**(6-k) for k in range(7)))
assert s.expand(Ja(0)-720*Q)==0 and s.expand(Ja(1)-720*P)==0
qq=t*w
poly_v=sum(s.diff(qq,t,k) for k in range(8)) # z=-1: (D+1)^-1 = alternating derivatives
poly_v=sum((-1)**k*s.diff(qq,t,k) for k in range(8))
assert s.simplify(poly_v.subs(t,1)-(P/Q).subs(z,-1)*poly_v.subs(t,0))==s.Rational(24,685)
coeff=[D.coeff(z,j) for j in range(7)]; num=s.expand(sum(coeff[j]*theta**k*z**(j+k)/s.factorial(k) for j in range(7) for k in range(7-j)))
assert s.simplify(num.subs(theta,1)-P*(1-d*z)**2)==0 and s.expand(num.subs(theta,0)-D)==0
M=[]
for k in range(7):
 n=s.expand(num-D*sum((theta*z)**j/s.factorial(j) for j in range(k+1)))
 assert all(s.simplify(n.coeff(z,i))==0 for i in range(k+1))
 M.append(s.factorial(k)*n/(D*z**(k+1)))
assert s.simplify(num/D-z*M[0]-1)==0
for k in range(1,7):assert s.simplify(k*M[k-1]-z*M[k]-theta**k)==0
L=s.expand(sum(coeff[j]*theta**(6-j)/s.factorial(6-j) for j in range(7))/coeff[6]); L=s.simplify(L)
assert s.simplify(L.subs(theta,s.Rational(1,6))+s.Rational(5075,15552)+1625*s.sqrt(2)/23328)==0
bern=[]
for arg in (v/2,(1+v)/2):
 p=s.Poly(s.expand(L.subs(theta,arg)),v); vec=[s.simplify(sum(p.nth(j)*s.Rational(comb(k,j),comb(6,j)) for j in range(k+1))) for k in range(7)]; assert all(bool(x>=-1) and bool(x<=1) for x in vec);bern.append([str(x) for x in vec])
kappa=(3*s.sqrt(2)-4)/6; sigma=-t*(2-t)*kappa+t*(1-t)**2/6
u=sigma; alphas=[]
for i in range(3):u=s.integrate(u,(t,0,v)).subs(v,t); alphas.append(s.simplify(u.subs(t,1)))
assert alphas==[s.Rational(11,24)-s.sqrt(2)/3,s.Rational(7,40)-s.sqrt(2)/8,s.Rational(17,360)-s.sqrt(2)/30]
assert s.simplify(s.integrate(t*sigma,(t,0,1))-(s.Rational(17,60)-5*s.sqrt(2)/24))==0
# Direct leading transfer using generic fixed polynomials up to degree 4 as a crosscheck (general proof analytic).
checks=[]
for B in (1-z,(1-z)**2,1+z**2+z**4):
 expr=-((1-B.subs(z,2*b)/B.subs(z,c))/(c-2*b)+2*(B.subs(z,b)/B.subs(z,c)-1)/(c-b))
 assert s.limit(c*expr,c,-s.oo)==1;checks.append(str(B))
print(json.dumps(dict(hurwitz=[str(x) for x in dets],pade_consistency=True,pade_imag_axis_identity=True,predictor_defect=True,E_minus1=str(s.N(Eref.subs(b,-1),25)),C_T1=str(s.N(Eref.subs(b,-1)**4/45,25)),hermite_invisible_witness='24/685',moment_removable_poles=7,monomial_reproduction=7,initial_layer_Bernstein=bern,alpha_coefficients=[str(x) for x in alphas],fixed_prefilter_controls=checks),indent=2))
