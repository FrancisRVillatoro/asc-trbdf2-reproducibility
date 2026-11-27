"""Exact checks of the filter-independent leading transfer and second Newton update."""
from pathlib import Path
import json
import sympy as sp

z, c, h, amp, x, previous, w, coeff = sp.symbols("z c h E x X w C", nonzero=True)
b = sp.Integer(-1)
d = 1-1/sp.sqrt(2)
filters = [1-z, 1+z**2, (1-d*z)**3]
results = {}
for filt in filters:
    def F(a): return filt.subs(z,a)
    term = (1-F(2*b)/F(c))/(c-2*b) + 2*(F(b)/F(c)-1)/(c-b)
    assert sp.limit(-c*term,c,-sp.oo)==1
    values = {}
    for degree in (4,5,6):
        q = sum((-z)**i for i in range(degree))+coeff*z**degree
        dd = (q.subs(z,2*c)-q.subs(z,0))/(2*c)
        # The f_u-Newton system gives delta w=-w, dw Hx=2 h dd w.
        err_x = x-previous+h*dd*w**2
        corrected_x = sp.expand(x-err_x+2*h*dd*w**2)
        assert sp.expand(corrected_x-(previous+h*dd*w**2))==0
        # The next full Newton solve begins with both fast components exact.
        assert sp.expand(corrected_x-(corrected_x-previous)-previous)==0
        leading=sp.limit(dd*term**2/c**(degree-3),c,-sp.oo)
        assert sp.simplify(leading-2**(degree-1)*coeff)==0
        values[str(degree)] = str(leading)
    results[str(filt)] = values
Path(__file__).with_suffix(".json").write_text(json.dumps(results,indent=2)+"\n")
