"""Exact comparisons with sampled rational evolution methods. Requires SymPy."""
import json
from math import factorial
from pathlib import Path

import sympy as sp

z, x = sp.symbols("z x")
P = 1 + z / 3 + z**2 / 30
Q = 1 - 2*z/3 + z**2/5 - z**3/30 + z**4/360
r = P/Q


def moment_sequence(degree):
    result = [sp.cancel((r - 1)/z)]
    for k in range(1, degree + 1):
        result.append(sp.cancel((k*result[-1] - 1)/z))
    return result


def integrate_polynomial(poly, moments):
    p = sp.Poly(poly, x)
    return sp.cancel(sum(p.nth(k)*m for k, m in enumerate(moments)))


def augmented_weights(degree, zvalue):
    # Basis 1,x,...,x^degree, derivative acts on coefficient column.
    T = sp.zeros(degree + 2)
    T[0, 0] = zvalue
    T[0, 1] = 1
    for k in range(1, degree + 1):
        T[k, k+1] = k
    eye = sp.eye(T.rows)
    Pt = eye + T/3 + T**2/30
    Qt = eye - 2*T/3 + T**2/5 - T**3/30 + T**4/360
    return list((Qt.inv()*Pt)[0, 1:])


def main():
    moments = moment_sequence(6)
    for zvalue in (0, -1, -10):
        assert augmented_weights(6, zvalue) == [m.subs(z, zvalue) for m in moments]
    report = {"augmented_block_agrees_at": [0, -1, -10], "six_node_cases": {}}
    for tag, nodes in (("history", range(-5, 1)), ("including_new_endpoint", range(-4, 2))):
        omega = sp.prod(x-c for c in nodes)
        normalized_error = sp.factor(z*integrate_polynomial(omega, moments))
        # Direct application of the augmented formula to the degree-five
        # interpolant of 6x^5−zx^6 gives an independent check at fixed z.
        for zvalue in [-1, -10]:
            source = sp.Poly(6*x**5 - zvalue*(x**6-omega), x)
            coeffs = [source.nth(k) for k in range(6)]
            actual = sum(a*b for a, b in zip(augmented_weights(5, zvalue), coeffs))
            assert actual - 1 == normalized_error.subs(z, zvalue)
        report["six_node_cases"][tag] = {
            "nodes": list(nodes), "normalized_error_numeric_minus_exact": str(normalized_error),
            "at_minus_one": str(normalized_error.subs(z, -1)),
            "stiff_limit": str(sp.limit(normalized_error, z, -sp.oo)),
        }

    history = list(range(-6, 1))
    bound = []
    for c in history:
        cardinal = sp.prod((x-v)/sp.Integer(c-v) for v in history if v != c)
        weight = integrate_polynomial(cardinal, moments)
        a = sp.Poly(sp.cancel(weight*Q).subs(z, -x), x)
        b = sp.Poly(Q.subs(z, -x), x)
        assert all(b.nth(i) > 0 for i in range(b.degree()+1))
        assert a.degree() <= b.degree()
        bound.append(max(abs(a.nth(i))/b.nth(i) for i in range(b.degree()+1)))
    local_bound = 1 + sum(B*factorial(j)*factorial(6-j)/factorial(7)
                          for j, B in enumerate(bound))
    report["seven_history_nodes"] = {
        "nodes": history, "weight_bounds": list(map(str, bound)),
        "sum_bound": str(sum(bound)), "one_step_constant_bound": str(local_bound),
        "extrapolation_lebesgue_at_one": sum(sp.binomial(7, j) for j in range(7)).__int__(),
    }
    assert local_bound == sp.Rational(151199, 75600)
    assert sum(bound) == sp.Rational(29023, 675)
    assert sp.gcd(P, Q) == 1

    # Identity with coefficients left symbolic, for all polynomials of degree ≤6.
    a = sp.symbols("a0:7")
    polynomial = sum(ak*x**k for k, ak in enumerate(a))
    def endpoint_jet(at):
        return sum(sp.diff(polynomial, x, k).subs(x, at)*z**(6-k) for k in range(7))
    assert sp.cancel(z**7 * integrate_polynomial(polynomial, moments)
                     - r*endpoint_jet(0) + endpoint_jet(1)) == 0
    report["general_jet_identity_verified_degree"] = 6
    Path(__file__).with_name("priority_certificate.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
