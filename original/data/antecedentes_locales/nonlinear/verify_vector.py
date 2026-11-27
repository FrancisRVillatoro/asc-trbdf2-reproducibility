"""Two-component, nonautonomous polynomial certificate with A J != J A."""
from pathlib import Path
import json
from verify_nonlinear import (zero,one,q,d,w,gamma,nodes,coefficient,product,
                              rational_weights,exponential_weights,act,fmt)

def field(Y,theta,k):
    x,y=Y
    return [(one if k==0 else theta if k==1 else zero)+coefficient(y,k)
            +theta*coefficient(y,k-1)+product(x,y,k),
            (-one if k==0 else zero)+2*coefficient(x,k)-product(x,x,k)
            +theta*coefficient(y,k-1)]
def exact_jet():
    Y=[[one],[one]]
    for k in range(6):
        f=field(Y,one,k)
        for i in range(2):
            Y[i].append(f[i]/q(k+1))
    return Y
def stages():
    a,b=[[one],[one]],[[one],[one]]
    for k in range(6):
        f0=([q(3),zero] if k==0 else [zero,zero])
        fa,fb=field(a,gamma,k),field(b,one,k)
        for i in range(2):
            a[i].append(d*(f0[i]+fa[i]))
            b[i].append(w*(f0[i]+fa[i])+d*fb[i])
    stage=[]
    for c in nodes:
        l=c*(c-one)/(gamma*(gamma-one))
        m=c*(c-gamma)/(one-gamma)
        stage.append([[one]+[l*a[i][k]+m*b[i][k] for k in range(1,7)]
                      for i in range(2)])
    return stage
def minus(a,b):
    return [[[x-y for x,y in zip(ae,be)] for ae,be in zip(ai,bi)] for ai,bi in zip(a,b)]
def run(avec):
    exact=exact_jet()
    Y=[[[v*t**k for k,v in enumerate(row)] for row in exact] for t in nodes]
    U=stages()
    e=minus(U,Y)
    direct=[[rational_weights(A,t) for A in avec] for t in nodes]
    volterra=[[exponential_weights(A,t) for A in avec] for t in nodes]
    jacobians=[]
    for t, (x,y) in zip(nodes,Y):
        I=[one,zero,zero,zero,zero,zero]; time=[zero,t,zero,zero,zero,zero]
        jacobians.append([[[y[k]-avec[0]*I[k] for k in range(6)],
                           [I[k]+time[k]+x[k] for k in range(6)]],
                          [[2*I[k]-2*x[k] for k in range(6)],
                           [time[k]-avec[1]*I[k] for k in range(6)]]])
    commutator_12=(avec[0]-avec[1])*jacobians[0][0][1][0]
    results=[]
    for sweep in range(1,5):
        G=[[[],[]] for j in nodes]; JE=[[[],[]] for j in nodes]
        for j,t in enumerate(nodes):
            for k in range(6):
                f=field(U[j],t,k)
                for a in range(2):
                    G[j][a].append(f[a]-avec[a]*U[j][a][k])
                    JE[j][a].append(sum((product(jacobians[j][a][b],e[j][b],k)
                                          for b in range(2)),zero))
        next_U=[]; next_e=[]
        for j in range(7):
            uj=[]; ej=[]
            for a in range(2):
                rr,weights=direct[j][a]
                uj.append([rr[0]]+[rr[k]+act(weights,[g[a] for g in G],k-1)
                                   for k in range(1,7)])
                ej.append([zero]+[act(volterra[j][a],[je[a] for je in JE],k-1)
                                  for k in range(1,7)])
            next_U.append(uj)
            next_e.append(ej)
        assert next_e==minus(next_U,Y)
        assert all(all(x==zero for x in component[:3+sweep]) for row in next_e for component in row)
        delta=minus(next_U,U)[-1]
        results.append([[fmt(x) for x in component[3:]] for component in delta])
        U,e=next_U,next_e
    assert U==Y
    return {'commutator_12':fmt(commutator_12),'increments':results}
if __name__=='__main__':
    result={'equations':["x'=1+t+(1+t)y+xy","y'=-1+2x-x^2+ty"],'initial':[1,1],
            'axes':'sweep,component,h degrees 3 through 6',
            'checks':'direct rational sweep = independent Volterra jet at all nodes through degree 6'}
    for pair in ([0,0],[-1,-3]):
        result[str(pair)]=run([q(a) for a in pair])
    assert result['[-1, -3]']['commutator_12']=='4'
    print(json.dumps(result,indent=2))
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
