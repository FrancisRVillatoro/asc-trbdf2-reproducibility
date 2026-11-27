"""Exact scalar obstruction and sharp-order witness for the history method."""
from pathlib import Path
import json
import sympy as sp

def main():
    z=sp.symbols("z")
    r=(1+z/3+z**2/30)/(1-2*z/3+z**2/5-z**3/30+z**4/360)
    r7=sp.series(r,z,0,8).coeff(z,7)
    moments=sp.Matrix([[sp.Rational(1,k+1) for k in range(6)]+[720*r7]])
    vand=sp.Matrix([[sp.Integer(c)**k for k in range(7)] for c in range(-6,1)])
    weights=moments*vand.inv()
    alternating=sum((-1)**j*w for j,w in enumerate(weights))
    boundary=-2/alternating
    error_constant=moments[-1]-sp.Rational(1,7)
    assert boundary==-sp.Rational(1350,29023)
    assert error_constant==-sp.Rational(1,105)
    data=dict(r7=str(r7),m6=str(720*r7),scalar_weights=[str(w) for w in weights],
              alternating_sum=str(alternating),necessary_bh_lower_bound=str(boundary),
              terminal_error_coefficient_for_yprime_t6=str(error_constant))
    Path(__file__).with_name("certificate.json").write_text(json.dumps(data,indent=2)+"\n")

if __name__=="__main__":
    main()
