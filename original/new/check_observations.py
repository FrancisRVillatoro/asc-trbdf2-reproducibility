"""Exact identities for the fixed-observation theorem and its Hermite example.

Run with Python and SymPy. A polynomial source invisible to the observations
is passed through the scalar operator (d/ds-z)^{-1} on polynomials.
"""
import json
from pathlib import Path

import sympy as sp


s, z = sp.symbols("s z")


def particular(source):
    """Polynomial v such that dv/ds-zv=source for nonzero z."""
    degree = sp.Poly(source, s).degree()
    return -sum(sp.diff(source, s, k) / z**(k+1) for k in range(degree+1))


def terminal_defect(v, symbol):
    return sp.factor(v.subs(s, 1)-symbol*v.subs(s, 0))


def main():
    # Generic cubic checks the derivative identity on an unspecialized polynomial.
    coefs = sp.symbols("a:4")
    generic = sum(a*s**k for k,a in enumerate(coefs))
    a_z = particular(generic)
    assert sp.expand(sp.diff(a_z, s)-z*a_z-generic) == 0
    assert sp.expand(particular(s*generic)-(s*a_z-sp.diff(a_z, z))) == 0

    # At 0 we observe q,q'; at 1 we observe q,...,q'''.
    omega = s**2 * (s-1)**4
    P = 1+z/3+z**2/30
    Q = 1-2*z/3+z**2/5-z**3/30+z**4/360
    R = P/Q
    observed = ((0, 2), (1, 4))
    for q in [omega,s*omega]:
        for t,mult in observed:
            assert all(sp.diff(q,s,k).subs(s,t)==0 for k in range(mult))
    v = particular(omega)
    jets = [sp.expand(-z**7*v.subs(s,t)) for t in (0,1)]
    assert sp.expand(jets[0]-720*Q) == sp.expand(jets[1]-720*P) == 0
    assert terminal_defect(v,R) == 0
    next_defect = terminal_defect(particular(s*omega),R)
    assert sp.cancel(next_defect-(R-sp.diff(R,z))*v.subs(s,0)) == 0
    defect_value = next_defect.subs(z,-1)
    assert defect_value != 0

    # Degree-six reproduction with the six Hermite data: compute the Hermite
    # interpolant of each source on a test basis of trajectories at z=-1.
    C = sp.Matrix([[sp.diff(s**k,s,ell).subs(s,t) for k in range(6)]
                   for t,mult in observed for ell in range(mult)])
    for k in range(7):
        trajectory = s**k
        q = sp.diff(trajectory,s)+trajectory
        obs = sp.Matrix([sp.diff(q,s,ell).subs(s,t)
                         for t,mult in observed for ell in range(mult)])
        qfit = sum(a*s**j for j,a in enumerate(C.inv()*obs))
        increment = terminal_defect(particular(qfit),R).subs(z,-1)
        assert sp.simplify(increment+R.subs(z,-1)*trajectory.subs(s,0)-1)==0
    record = dict(omega="s^2 (s-1)^4", J0=str(jets[0]), J1=str(jets[1]),
                  degree_six_basis_hermite=True, test_argument=-1,
                  degree_seven_invisible_source="s^3 (s-1)^4",
                  exact_minus_homogeneous_prediction=str(defect_value),
                  generic_cubic_inverse_derivative_identity=True)
    Path(__file__).with_suffix(".json").write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
