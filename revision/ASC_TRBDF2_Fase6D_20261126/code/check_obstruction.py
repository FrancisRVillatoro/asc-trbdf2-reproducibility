#!/usr/bin/env python3
"""Independent material jets and full triangular map in deviation coordinates."""
import sympy as s, mpmath as m, csv,json
from pathlib import Path
O=Path(__file__).resolve().parents[1]/'results';O.mkdir(exist_ok=True)
e,w,x,b,c,h,z=s.symbols('e w x b c h z'); V=(e,w,x); F=s.Matrix([b*e,c*w+h*e**2,h*w**2]); J=F.jacobian(V)
js=[s.Matrix(V)]
for k in range(8):js.append(s.expand(js[-1].jacobian(V)*F))
def dd(p,u,v):return s.cancel((p.subs(z,u)-p.subs(z,v))/(u-v))
co=s.symbols('a1:4'); B=1+sum(a*z**k for k,a in enumerate(co,1))
M=s.eye(3)+sum((a*J**k for k,a in enumerate(co,1)),s.zeros(3)); D=js[0]+sum((a*js[k] for k,a in enumerate(co,1)),s.zeros(3,1))
l0=s.cancel(D[0]/M[0,0]);l1=s.cancel((D[1]-M[1,0]*l0)/M[1,1]);assert s.cancel(e-l0)==0
assert s.cancel(w-l1+h*e**2*(dd(B,c,2*b)-2*dd(B,c,b))/B.subs(z,c))==0
Q=1-2*z/3+z*z/5-z**3/30+z**4/360
H=sum((Q.coeff(z,k)*js[k] for k in range(5)),s.zeros(3,1)); Hj=H.jacobian(V).subs(e,0); H=H.subs(e,0)
assert s.simplify(H[2]-x-h*dd(Q,0,2*c)*w**2)==0 and s.simplify(Hj[2,1]-2*h*dd(Q,0,2*c)*w)==0
assert s.expand(dd(Q,0,2*c)-(c**3-6*c*c+18*c-30)/45)==0
for k in range(1,9):
 assert s.simplify(js[k][2].subs(e,0)-h*(2*c)**(k-1)*w**2)==0
 assert s.simplify(js[k][1].subs(e,0)-c**k*w)==0
for deg in range(1,6):
 a=s.symbols('A1:'+str(deg+1));p=1+sum(a[k-1]*z**k for k in range(1,deg+1));num,den=s.fraction(s.cancel(-c*(dd(p,c,2*b)-2*dd(p,c,b))/p.subs(z,c)))
 assert s.Poly(num,c).degree()==s.Poly(den,c).degree() and s.simplify(s.Poly(num,c).LC()/s.Poly(den,c).LC()-1)==0
d=1-1/s.sqrt(2);g=2*d;a=(1-d)/2;E=(a*b*g**3/(2*(1-d*b))+3*(a*g*g+d)-1)/(1-d*b);Ec=(1-s.sqrt(2))*(b-4-2*s.sqrt(2))/(b-2-s.sqrt(2))**2
assert s.simplify(E-Ec)==0
(O/'symbolic_checks.json').write_text(json.dumps({'generic_cubic_prefilter':'PASS','Pade_residual_and_derivative':'PASS','monomial_terminal_jets_degrees_1_to_8':'PASS','generic_prefilter_asymptotic_degrees_1_to_5':'PASS','predictor':'PASS','E_minus1':str(s.N(Ec.subs(b,-1),40)),'C_T1':str(s.N(Ec.subs(b,-1)**4/45,40))},indent=2)+'\n')
fn=[s.lambdify((*V,b,c,h),j,'mpmath',cse=True) for j in js]; jf=[s.lambdify((*V,b,c,h),j.jacobian(V),'mpmath',cse=True) for j in js]
m.mp.dps=260;d=1-1/m.sqrt(2);g=2*d;a=(1-d)/2

def power(r,d):return [m.mpf(int(s.binomial(r,k)))*(-d)**k for k in range(r+1)]
def pc(q):return [sum(q[j]/m.factorial(k-j) for j in range(min(k,len(q)-1)+1)) for k in range(4)]
def poly(q,J):
 ans=m.zeros(3);p=m.eye(3)
 for t in q:ans+=t*p;p=p*J
 return ans
def val(q,v,b,c,h,jac=False):return sum((a*(jf if jac else fn)[k](*v,b,c,h) for k,a in enumerate(q)),m.zeros(3,3 if jac else 1))
def solve(M,v):
 y=m.zeros(3,1)
 for i in range(3):y[i]=(v[i]-sum(M[i,j]*y[j] for j in range(i)))/M[i,i]
 return y
Qm=[m.mpf(1),-m.mpf(2)/3,m.mpf(1)/5,-m.mpf(1)/30,m.mpf(1)/360];Pm=[m.mpf(1),m.mpf(1)/3,m.mpf(1)/30]
Bs={'linear':power(1,m.mpf(1)),'cubic':power(3,d),'quartic':[1,0,1,0,1],'constant':[1]}
# Exact transformed RK rows including cubic defects. Full state retained.
def run(N,q,key,Q,P,bounded,second=False):
 h=m.mpf(1)/N;b=m.mpf(-1);c=-h**(-q);amp=h if bounded else m.mpf(1);neutral=m.sqrt(1-h*h) if bounded else m.mpf(0)
 B=Bs[key];PB=pc(B);v=m.zeros(3,1);act=fast=m.mpf(0)
 def rhs(v):return m.matrix([b*v[0],c*v[1]+h*v[0]**2,h*v[1]**2])
 def row(base,defect):
  e=(base[0]+amp*defect)/(1-d*b);w=(base[1]+d*h*e**2)/(1-d*c);x=base[2]+neutral*defect+d*h*w**2
  return m.matrix([e,w,x])
 for n in range(N):
  Yg=row(v+d*rhs(v),(g*h)**3/2)
  U=row(v+a*(rhs(v)+rhs(Yg)),h**3*(3*(a*g*g+d)-1))
  J=m.matrix([[b,0,0],[2*h*U[0],c,0],[0,2*h*U[1],0]])
  W=U-solve(poly(B,J),val(B,U,b,c,h)-val(PB,v,b,c,h))
  V=W-solve(val(Q,W,b,c,h,True),val(Q,W,b,c,h)-val(P,v,b,c,h))
  if second:V=V-solve(val(Q,V,b,c,h,True),val(Q,V,b,c,h)-val(P,v,b,c,h))
  for p in (Yg,U,W,V):act=max(act,abs(p[0]),abs(p[1]))
  fast=max(fast,abs(V[0]),abs(V[1]));v=V
 ee=(1-m.sqrt(2))*(b-4-2*m.sqrt(2))/(b-2-m.sqrt(2))**2;r=len(Q)-1;lead=2**(r-1)*Q[-1]*ee**4*h**(18 if bounded else 14)*c**(r-3)
 return dict(N=N,q=m.nstr(q,16),filter=key,r=r,bounded=int(bounded),second_Newton=int(second),signed_error=m.nstr(v[2],25),leading=m.nstr(lead,25),rel_leading=m.nstr(abs(v[2]/lead-1),12),fast_reset=m.nstr(fast,10),max_active=m.nstr(act,10))
def save(name,rows):
 with (O/name).open('w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
rows=[run(N,m.mpf(q),k,Qm,Pm,b) for b,qs in [(False,[6,8,10,14,16]),(True,[10,12,15,18,20])] for q in qs for N in (8,16,32) for k in ('linear','cubic','quartic')];save('regimes.csv',rows)
extra=[run(N,m.mpf(14)/(r-3),k,power(r,m.mpf(1)),pc(power(r,m.mpf(1))),False) for r in (4,5,6,7) for N in (8,16,32) for k in ('linear','cubic','quartic')];save('terminal_degrees.csv',extra)
controls=[run(N,m.mpf(q),k,Qm,Pm,b,second) for b,q in ((False,14),(True,18)) for N in (8,16,32) for k,second in (('constant',False),('cubic',True))];save('controls.csv',controls)
print(len(rows),len(extra),len(controls),'complete')
