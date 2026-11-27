#!/usr/bin/env python3
"""Independent fixed-field scalar and formal transfer checks, exact Q(sqrt(2)).
No imports from the original ASC code. The noncommutative calculation uses
formal operators and verifies truncation identities, not a new convergence proof.
"""
import json
from pathlib import Path
import sympy as s
from math import factorial

K=s.QQ.algebraic_field(s.sqrt(2)); zero,one=K.zero,K.one
q=lambda v: K.from_sympy(s.sympify(v))
show=lambda v: s.sstr(K.to_sympy(v))
N=7
def series(v): return (list(v)+[zero]*(N+1))[:N+1]
def add(a,b): return [x+y for x,y in zip(a,b)]
def scale(a,c): return [c*x for x in a]
def mul(a,b): return [sum((a[i]*b[k-i] for i in range(k+1)),zero) for k in range(N+1)]
def div(a,b):
    c=[]
    for k in range(N+1): c.append((a[k]-sum((b[i]*c[k-i] for i in range(1,k+1)),zero))/b[0])
    return c
r2=q(s.sqrt(2)); d=one-r2/2
rtr=div(series([one,one-2*d]),series([one,-2*d,d*d]))
rp=div(series([one,one/3,one/30]),series([one,-2*one/3,one/5,-one/30,one/360]))
exp=[one/factorial(k) for k in range(N+1)]
base=series([one]); t=add(rtr,scale(base,-one)); power=base; log=series([])
for k in range(1,N+1):
    power=mul(power,t); log=add(log,scale(power,one*((-1)**(k+1))/k))
a2,a3,a4,a5=log[3:7]
F={2:a2,3:a3,4:a4-3*a2*a2,5:a5-7*a2*a3-a2*a2/2}
cols={j:[-v*(k-j)*rtr[k-j] if k>=j+1 else zero for k in range(N+1)] for j,v in F.items()}
asctotal=rtr[:]
for col in cols.values(): asctotal=add(asctotal,col)
assert asctotal[:7]==exp[:7]==rp[:7]
assert cols[3][4]==q(s.Rational(17,8)-3*s.sqrt(2)/2) and cols[3][4]!=zero
scalar_endpoints=[rtr,rp,rp,rp,rp] # g_B=0 implies each sweep returns R_1
scalar_increments=[add(scalar_endpoints[k],scale(scalar_endpoints[k-1],-one)) for k in range(1,5)]
assert scalar_increments[1:]==[series([]) for _ in range(3)]
assert asctotal[7]-rp[7]==q(-s.Rational(369953,2700)+s.Rational(7751,80)*s.sqrt(2))
# Without the second variation adjustment in F5, the local defect at h^6 is nonzero.
wrong=asctotal[:]; wrong[6]-=a2*a2/2
assert exp[6]-wrong[6]==a2*a2/2!=zero

# Transfer through degree six: distinct noncommutative coefficient symbols.
h=s.Symbol('h'); L1,L2,L3=s.symbols('L1 L2 L3',commutative=False)
G3,G4,G5,G6=s.symbols('G3 G4 G5 G6',commutative=False)
# A_j denotes the lifted stage jet of ASC column j, whose leading degree is j+1.
columns={j:sum(h**r*s.Symbol(f'A{j}_{r}',commutative=False) for r in range(j+1,7)) for j in range(2,6)}
gap=sum(h**r*v for r,v in zip(range(3,7),[G3,G4,G5,G6]))
L=h*L1+h**2*L2+h**3*L3
trunc=lambda p:s.Add(*[h**n*s.expand(p).coeff(h,n) for n in range(7)])
def blocks(seed):
    powers=[seed]
    for _ in range(4): powers.append(trunc(L*powers[-1]))
    assert powers[-1]==0
    inc=[s.expand(powers[k]-powers[k+1]) for k in range(4)]
    assert s.expand(sum(inc)-seed)==0
    return inc
B=blocks(sum(columns.values())+gap)
bycol={j:blocks(c) for j,c in columns.items()}; gapcol=blocks(gap)
orders={}
for j,c in bycol.items():
    orders[j]=[]
    for k,p in enumerate(c,1):
        first=next((n for n in range(7) if p.coeff(h,n)!=0),None)
        assert first==(j+k if j+k<=6 else None)
        orders[j].append(first)
for k in range(4): assert s.expand(B[k]-gapcol[k]-sum(c[k] for c in bycol.values()))==0
# Specific TR-BDF2 cubic interior defect and leading coefficients.
theta=s.Symbol('theta'); kap=(3*s.sqrt(2)-4)/6
sig=-theta*(2-theta)*kap+theta*(1-theta)**2/6
alphas=[s.simplify(s.integrate((1-theta)**k*sig,(theta,0,1))/factorial(k)) for k in range(3)]
assert all(s.simplify(a-b)==0 for a,b in zip(alphas,[s.Rational(11,24)-s.sqrt(2)/3,s.Rational(7,40)-s.sqrt(2)/8,s.Rational(17,360)-s.sqrt(2)/30]))
eta=s.simplify(s.integrate(theta*sig,(theta,0,1)))
assert s.simplify(eta-(s.Rational(17,60)-5*s.sqrt(2)/24))==0
report={"field":"Q(sqrt(2))","scalar_modified_coefficients":{str(j):show(v) for j,v in zip(range(2,6),[a2,a3,a4,a5])},"scalar_F":{str(j):show(v) for j,v in F.items()},"scalar_C3_z4":show(cols[3][4]),"scalar_ASC_minus_Pade_z7":show(asctotal[7]-rp[7]),"scalar_local_error_if_F5_second_variation_omitted_z6":show(exp[6]-wrong[6]),"scalar_total_match_through_degree_6":True,"first_possible_degrees_by_lifted_column_and_sweep":orders,"ordered_block_telescoping":True,"linear_decomposition_includes_interpolation_gap":True,"alpha2_alpha3_alpha4":[str(v) for v in alphas],"refreshed_one_sweep_eta":str(eta)}
p=Path(__file__).resolve().parent.parent/'results'/'transfer_check.json'; p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
