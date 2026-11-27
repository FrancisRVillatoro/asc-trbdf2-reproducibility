"""Exact endpoint weights in the zero-eigenvalue limit and sextic forcing test."""
from fractions import Fraction as F
from math import factorial, comb
import json
from pathlib import Path

q = [F(1),F(-2,3),F(1,5),F(-1,30),F(1,360)]
p = [F(1),F(1,3),F(1,30)]
r = []
for m in range(8):
    numerator = p[m] if m < len(p) else 0
    r.append(numerator - sum(q[j]*r[m-j] for j in range(1,min(len(q),m+1))))
moments = [factorial(k)*r[k+1] for k in range(7)]
assert moments[:-1] == [F(1,k+1) for k in range(6)]
assert moments[-1] == F(2,15)
ordinary = [F(n,840) for n in [41,216,27,272,27,216,41]]
lead = [F(6**6,factorial(6))*(-1)**(6-j)*comb(6,j) for j in range(7)]
weights = [w + (moments[-1]-F(1,7))*a for w,a in zip(ordinary,lead)]
nodes = [F(j,6) for j in range(7)]
for k in range(7):
    assert sum(w*c**k for w,c in zip(weights,nodes)) == moments[k]
samples = {}
for n in [1,2,5,8]:
    h=F(1,n)
    u=sum(h*w*((i+c)*h)**6 for i in range(n) for c,w in zip(nodes,weights))
    assert u-F(1,7) == -h**6/105
    samples[n] = str(u-F(1,7))
result = dict(endpoint_pade_exp_difference_degree_7=str(r[7]-F(1,factorial(7))),
              rational_endpoint_weights=[str(w) for w in weights],
              l1_weights=str(sum(map(abs,weights))),
              sextic_error_T1_by_N=samples)
out = Path(__file__).with_name("cuadratura_sextica.json")
out.write_text(json.dumps(result,indent=2)+'\n')
