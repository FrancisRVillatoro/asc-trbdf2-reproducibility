"""Exact one-step jets on y'=1+t+(1+t)y+y^2, y(0)=1.

Compute each rational sweep by expanding its actual weights, then independently
compare against iterated *linearized* Volterra integrals on the initial error.
All coefficients lie in Q(sqrt(2)). The exact solution jet comes from the ODE.
"""
from pathlib import Path
from math import factorial
import json
import sympy as s

K = s.QQ.algebraic_field(s.sqrt(2))
zero, one, root = K.zero, K.one, K.unit
def q(a, b=1):
    return K.convert(s.Rational(a, b))

degree = 6
nodes = [q(j, 6) for j in range(7)]
d = one - root / q(2)
gamma = 2*d
w = (one-d)/q(2)
# Each row lists the coefficients of the j-th Lagrange cardinal polynomial.
inverse = s.Matrix([[s.Rational(j,6)**k for k in range(7)] for j in range(7)]).inv()
cards = [[K.convert(inverse[k,j]) for k in range(7)] for j in range(7)]

def coefficient(seq,k):
    return seq[k] if 0 <= k < len(seq) else zero
def product(u,v,k):
    return sum((coefficient(u,j)*coefficient(v,k-j) for j in range(k+1)),zero)
def g_coefficient(Y,theta,A,k):
    return ((one if k==0 else theta if k==1 else zero)
            +(one-A)*coefficient(Y,k)+theta*coefficient(Y,k-1)+product(Y,Y,k))
def make_exact():
    y=[one]
    for k in range(degree):
        y.append(g_coefficient(y,one,zero,k)/q(k+1))
    return y
def make_predictor():
    Ya,Yb=[one],[one]
    for k in range(degree):
        f0=q(3) if k==0 else zero
        fa=g_coefficient(Ya,gamma,zero,k)
        fb=g_coefficient(Yb,one,zero,k)
        Ya.append(d*(f0+fa))
        Yb.append(w*(f0+fa)+d*fb)
    stages=[]
    for c in nodes:
        la=c*(c-one)/(gamma*(gamma-one))
        lb=c*(c-gamma)/(one-gamma)
        stages.append([one]+[la*Ya[k]+lb*Yb[k] for k in range(1,degree+1)])
    return stages
def check_predictor_reconstruction(exact,predictor):
    """Through h^6 only the linearized TR residual is required."""
    kappa0=root/2-q(2,3)
    # Material derivatives of F2 at the base state.
    source=[kappa0*q(factorial(k))*exact[k] for k in range(7)]
    ga=[zero]*7
    gb=[zero]*7
    ja=[2*exact[k]*gamma**k + (one if k==0 else gamma if k==1 else zero)
        for k in range(7)]
    jb=[2*exact[k] + (one if k==0 or k==1 else zero) for k in range(7)]
    for k in range(3,7):
        yk=source[k]/kappa0
        ra=yk*(d*gamma**(k-1)/q(factorial(k-1))-gamma**k/q(factorial(k)))
        rb=yk*((w*gamma**(k-1)+d)/q(factorial(k-1))-one/q(factorial(k)))
        ga[k]=ra+d*product(ja,ga,k-1)
        gb[k]=rb+w*product(ja,ga,k-1)+d*product(jb,gb,k-1)
    for theta,u in zip(nodes,predictor):
        a=theta*(theta-one)/(gamma*(gamma-one))
        b=theta*(theta-gamma)/(one-gamma)
        for k in range(3,7):
            reconstructed=a*ga[k]+b*gb[k]+exact[k]*(a*gamma**k+b-theta**k)
            assert reconstructed==u[k]-exact[k]*theta**k

def rational_weights(A,theta):
    D=[product([one,q(-2,3),q(1,5),q(-1,30),q(1,360)],[one,-2*d,d*d],k)
       for k in range(7)]
    r=[]
    for k in range(13):
        numerator=(sum((D[j]*theta**(k-j)/q(factorial(k-j))
                       for j in range(k+1)),zero) if k<=degree else zero)
        r.append(numerator-sum((D[j]*r[k-j] for j in range(1,min(k,6)+1)),zero))
    return [r[k]*A**k for k in range(7)],[
        [sum((card[l]*q(factorial(l))*r[m+l+1] for l in range(7)),zero)*A**m
         for m in range(6)] for card in cards]
def exponential_weights(A,theta):
    return [[sum((card[l]*q(factorial(l),factorial(l+m+1))*theta**(l+m+1)
                 for l in range(7)),zero)*A**m for m in range(6)] for card in cards]
def act(weights,inputs,k):
    return sum((weights[j][m]*inputs[j][k-m] for j in range(7) for m in range(k+1)),zero)
def difference(a,b):
    return [[x-y for x,y in zip(row_a,row_b)] for row_a,row_b in zip(a,b)]
def run(A):
    exact=make_exact()
    Y=[[a*t**k for k,a in enumerate(exact)] for t in nodes]
    U=make_predictor()
    check_predictor_reconstruction(exact,U)
    E=difference(U,Y)
    W=[rational_weights(A,t) for t in nodes]
    V=[exponential_weights(A,t) for t in nodes]
    J=[[((one-A) if k==0 else t if k==1 else zero)+2*y[k]
       for k in range(6)] for t,y in zip(nodes,Y)]
    jets=[]
    for sweep in range(1,5):
        G=[[g_coefficient(y,t,A,k) for k in range(6)] for t,y in zip(nodes,U)]
        U_next=[[r[0]]+[r[k]+act(weights,G,k-1) for k in range(1,7)] for r,weights in W]
        JE=[[product(j,e,k) for k in range(6)] for j,e in zip(J,E)]
        E_next=[[zero]+[act(weights,JE,k-1) for k in range(1,7)] for weights in V]
        assert E_next==difference(U_next,Y)
        assert all(all(x==zero for x in row[:3+sweep]) for row in E_next)
        delta=difference(U_next,U)[-1]
        jets.append(delta[3:])
        U,E=U_next,E_next
    assert U==Y
    return jets

def fmt(a):
    return str(K.to_sympy(a).expand())
if __name__=='__main__':
    result={}
    for A in (zero,q(-2)):
        jets=run(A)
        J=q(3)-A       # f_y(0,1)=3
        jerk=q(6)*make_exact()[3]
        leading=[root/2-q(2,3), root/3-q(11,24),root/8-q(7,40),root/30-q(17,360)]
        assert all(jets[k][k]==-leading[k]*J**k*jerk for k in range(4))
        result[fmt(A)]=[[fmt(x) for x in row] for row in jets]
    out={'equation':'y_prime = 1+t+(1+t)*y+y^2; y(0)=1', 'jerk':fmt(jerk),
         'entry':'rows: increments 1..4; columns: h^3,h^4,h^5,h^6',
         'predictor_reconstruction_from_material_derivatives_of_F2':True,
         'rational_direct_equals_linearized_Volterra_at_all_nodes':True, 'splits_A':result}
    print(json.dumps(out,indent=2))
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')
