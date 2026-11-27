from pathlib import Path
import csv,json,sys,math,hashlib,platform
import sympy as S
import mpmath as m
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p/'original'))
import rational as original
m.mp.dps=80

def csvout(name,rows):
    with (p/'results'/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def js(name,data): (p/'results'/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
z,t=S.symbols('z theta');d=1-1/S.sqrt(2);Q=1-2*z/3+z*z/5-z**3/30+z**4/360;P=1+z/3+z*z/30
D=S.Poly(Q*(1-d*z)**2,z);ds=[D.nth(j) for j in range(7)]
L=S.expand(sum(ds[j]*t**(6-j)/S.factorial(6-j) for j in range(7))/ds[6]);N=sum(sum(ds[j]*t**(k-j)/S.factorial(k-j) for j in range(k+1))*z**k for k in range(7))
assert S.simplify(N.subs(t,0)-D.as_expr())==0 and S.simplify(N.subs(t,1)-P*(1-d*z)**2)==0
assert S.simplify(L.subs(t,S.Rational(1,6))+S.Rational(5075,15552)+S.Rational(1625,23328)*S.sqrt(2))==0
assert S.simplify(L.subs(t,0)-1)==0 and S.simplify(L.subs(t,1))==0
assert S.limit(z*z*P/Q,z,-S.oo)==12
# Exact signs in Q(sqrt(2)), no floating-point comparisons.
def nonneg(v):
    v=S.expand(S.simplify(v));b=v.coeff(S.sqrt(2));a=v-b*S.sqrt(2)
    assert a.is_Rational and b.is_Rational
    if a>=0 and b>=0:return True
    if a<0 and b<0:return False
    return a*a>=2*b*b if a>=0 else 2*b*b>=a*a
blocks=[]
for a,b in [(0,S.Rational(1,2)),(S.Rational(1,2),1)]:
    C=S.Poly(L.subs(t,a+(b-a)*t),t)
    bc=[S.simplify(sum(C.nth(j)*S.Rational(math.comb(k,j),math.comb(6,j)) for j in range(k+1))) for k in range(7)]
    assert all(nonneg(1+c) and nonneg(1-c) for c in bc)
    blocks.append(dict(interval=[str(a),str(b)],coefficients=list(map(str,bc))))
lf=S.lambdify(t,L,'numpy'); roots=S.nroots(S.diff(L,t),maxsteps=100); crit=[float(S.re(r)) for r in roots if abs(float(S.im(r)))<1e-12 and 0<float(S.re(r))<1]
js('symbolic_certificate.json',dict(D_coefficients=list(map(str,map(S.simplify,ds))),L_factored=str(S.factor(L,extension=S.sqrt(2))),L_nodes=[float(S.simplify(L.subs(t,S.Rational(i,6)))) for i in range(7)],L_at_one_sixth=str(S.simplify(L.subs(t,S.Rational(1,6)))),L_prime_zero=str(S.simplify(S.diff(L,t).subs(t,0))),bernstein=blocks,bernstein_bound_exact=True,endpoint_limit_z_squared=12,critical_points_numeric=[dict(theta=r,L=float(lf(r))) for r in crit]))
# Reindex the numerator in powers of theta, independently of the archived kernel.
dm=1-1/m.sqrt(2); q=[m.mpf(1),-m.mpf(2)/3,m.mpf(1)/5,-m.mpf(1)/30,m.mpf(1)/360];tr=[1,-2*dm,dm*dm];dd=[sum(a*b for j,a in enumerate(q) for k,b in enumerate(tr) if j+k==i) for i in range(7)]
def coeffs(x):
    z=-m.mpf(x);den=sum(dd[j]*z**j for j in range(7))
    return [z**k/m.factorial(k)*sum(dd[j]*z**j for j in range(7-k))/den for k in range(7)]
def ev(c,t):return m.polyval(c[::-1],t)
def bisect(f,a,b,fa):
    for _ in range(100):
        c=(a+b)/2;fc=f(c)
        if fc==0:return c
        if (fc>0)==(fa>0):a,fa=c,fc
        else:b=c
    return (a+b)/2

def extrema(x):
    # F=R-exp, F^(7)>0. Isolate stationary points by recursively partitioning
    # into monotonic intervals. Finite-x roots numerical, not interval-certified.
    x=m.mpf(x);c=coeffs(x);cs=[c]
    for k in range(6):cs.append([j*v for j,v in enumerate(cs[-1]) if j])
    def F(k,t):return ev(cs[k],t)-(-x)**k*m.exp(-x*t)
    roots=[]
    for k in range(6,0,-1):
        f=lambda t:F(k,t);pts=[m.mpf(0)]+roots+[m.mpf(1)];vs=[f(t) for t in pts];new=[]
        for a,b,fa,fb in zip(pts[:-1],pts[1:],vs[:-1],vs[1:]):
            if fa==0 and a>0:new.append(a)
            if fa*fb<0:new.append(bisect(f,a,b,fa))
        roots=new
    pts=[m.mpf(0)]+roots+[m.mpf(1)];vs=[F(0,t) for t in pts];i=max(range(len(pts)),key=lambda i:abs(vs[i]));ep=(1-x/3+x*x/30)/(1+2*x/3+x*x/5+x**3/30+x**4/360)
    assert abs(ev(c,1)-ep)<m.mpf('1e-75')
    return dict(x=float(x),theta_max=float(pts[i]),signed_error_at_max=float(vs[i]),max_dense_error=float(abs(vs[i])),max_seven_node_error=float(max(abs(F(0,m.mpf(j)/6)) for j in range(7))),R_one_sixth=float(ev(c,m.mpf(1)/6)),exact_one_sixth=float(m.exp(-x/6)),R_endpoint=float(ep),endpoint_abs_error=float(abs(ep-m.exp(-x))),stationary_count=len(roots))
xs=sorted(set(np.geomspace(.001,1e10,53).tolist()+[.001,.01,.1,.3,1,3,10,30,100,300,1000,1e4,1e5,1e6,1e8,1e10]));rows=[extrema(x) for x in xs];csvout('error_vs_stiffness.csv',rows)
lookup={r['x']:r for r in rows}
for r in json.loads((p/'original/review.json').read_text())['finite_arguments']:assert abs(lookup[-r['z']]['R_one_sixth']-r['R_at_one_sixth'])<1e-14
class Scalar:
    def __init__(self,lam,prepared=False):self.lam=lam;self.eig=np.array([lam]);self.prepared=prepared
    def to_modes(self,y):return y
    from_modes=to_modes
    def forcing(self,t):
        t=np.asarray(t);return 6*t**5-self.lam*(1+t**6) if self.prepared else np.zeros_like(t)
    def g(self,t,u):return self.forcing(t)[...,None]+np.zeros_like(u)
    g_batch=g
    def f(self,t,u):return self.lam*u+self.g(t,u)
    def solve_stage(self,t,rhs,shift,guess,counts):return (rhs+shift*self.forcing(t))/(1-shift*self.lam)
checks=[]
for x in [0.,.001,.1,1,10,100,1000,1e4,1e6,1e10,1e100]:
    c=coeffs(x);r,_=original.spectral_weights(np.array([-x]));ref=np.array([float(ev(c,m.mpf(j)/6)) for j in range(7)]);dif=float(np.max(np.abs(r[:,0]-ref)));assert dif<2e-14
    checks.append(dict(x=x,max_node_discrepancy=dif))
csvout('kernel_nodes.csv',checks);steps=[]
for x in [.1,1,10,100,1000,1e4,1e6,1e10]:
    grid=np.unique(np.r_[np.linspace(0,1,1001),np.geomspace(1e-12,1,600),lookup[x]['theta_max']]);model=Scalar(-x)
    y,counts=original.solve_rational(original.RationalPlan(model,1,0.,1.,grid),np.array([1.]));pred=np.polynomial.polynomial.polyval(grid,[float(v) for v in coeffs(x)]);dif=float(np.max(np.abs(y[:,0]-pred)));assert dif<3e-13
    model=Scalar(-x,True);yp,_=original.solve_rational(original.RationalPlan(model,1,0.,1.,grid),np.array([1.]));prep=float(np.max(np.abs(yp[:,0]-(1+grid**6))));assert prep<2e-10
    steps.append(dict(x=x,dense_implementation_max_discrepancy=dif,dense_sampled_unprepared_error=float(np.max(np.abs(y[:,0]-np.exp(-x*grid)))),prepared_degree6_error=prep,sample_count=len(grid),sweep_g_count=counts['g']))
csvout('implementation_checks.csv',steps)
# Supplemental figures.
theta=np.linspace(0,1,2001);fig,axs=plt.subplots(2,1,figsize=(7.2,6.1),layout='constrained');ax=axs[0]
for x,col in [(10,'#0072B2'),(100,'#D55E00'),(1000,'#009E73')]:
    ax.plot(theta,np.polynomial.polynomial.polyval(theta,[float(v) for v in coeffs(x)]),color=col,lw=1.6,label=fr'$R_\theta(-{x})$');ax.plot(theta,np.exp(-x*theta),color=col,lw=1.1,ls=':',label=fr'$e^{{-{x}\theta}}$')
ax.plot(theta,lf(theta),color='black',ls='--',lw=1.5,label=r'$L(\theta)$');ax.axhline(0,color='.6',lw=.7);ax.scatter([1/6],[lf(1/6)],s=19,color='black',zorder=5)
ax.set(xlim=(0,1),ylim=(-.53,1.05),xlabel=r'Position in step $\theta$',ylabel='Amplification',title='(a) Unresolved initial layer');ax.grid(alpha=.18);ax.legend(ncol=3,fontsize=8,frameon=False,loc='upper right')
ax=axs[1];rr=[r for r in rows if r['x']>=.1];xx=[r['x'] for r in rr]
for k,lab,ls in [('max_dense_error','Maximum over full step','-'),('max_seven_node_error','Maximum at seven stage nodes','--'),('endpoint_abs_error','Endpoint error',':')]:ax.loglog(xx,[r[k] for r in rr],ls=ls,lw=1.8,label=lab)
ax.axhline(1,color='.45',lw=.8);ax.axhline(abs(lf(1/6)),color='.65',lw=.8,ls='--');ax.set(xlim=(.1,1e10),xlabel=r'Stiffness $x=-h\lambda$',ylabel='Absolute error',title='(b) Interior error versus endpoint damping');ax.grid(alpha=.18,which='major');ax.legend(loc='lower center',frameon=False,fontsize=8.5)
for ext in ['pdf','svg','png']:fig.savefig(p/'figures'/f'initial_layer.{ext}',dpi=180)
plt.close(fig);fig,ax=plt.subplots(figsize=(6.9,3),layout='constrained');s=np.linspace(0,10,1001)
for x in [100,1000,10000]:ax.plot(s,np.polynomial.polynomial.polyval(s/x,[float(v) for v in coeffs(x)]),label=fr'$R_{{s/x}}(-x),\ x={x}$')
ax.plot(s,np.exp(-s),color='black',ls='--',label=r'$e^{-s}$');ax.axhline(1,color='.5',lw=.7);ax.set(xlabel=r'Fast time $s=x\theta$',ylabel='Amplification',ylim=(-.20,1.05),xlim=(0,10));ax.grid(alpha=.18);ax.legend(frameon=False,fontsize=8)
for ext in ['pdf','svg','png']:fig.savefig(p/'figures'/f'inner_scaling.{ext}',dpi=180)
plt.close(fig)
js('environment.json',dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,sympy=S.__version__,mpmath=m.__version__,matplotlib=matplotlib.__version__,decimal_precision=m.mp.dps,archived_rational_sha256=hashlib.sha256((p/'original/rational.py').read_bytes()).hexdigest(),num_stiffness_values=len(rows)))
print('PASS: exact certificate, four reviewer values,',len(rows),'stiffness values,',len(checks),'kernel cases,',len(steps),'full scalar steps and prepared controls')
print('Maximum node discrepancy',max(r['max_node_discrepancy'] for r in checks),'maximum dense discrepancy',max(r['dense_implementation_max_discrepancy'] for r in steps),'prepared error',max(r['prepared_degree6_error'] for r in steps))
for x in [.1,1,10,100,1000,1e4,1e6,1e10]:print(lookup[x])
