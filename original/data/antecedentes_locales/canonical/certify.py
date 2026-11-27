"""Compare the archived classical ASC source maps with the direct modified field.

Run as python certify.py. Requires Python 3 and SymPy. Coefficients multiply
unscaled elementary differentials. Output contains exact strings in Q(sqrt(2)).
"""
import json
import math
from pathlib import Path

import sympy as sp

import rooted_trees as rt


def rows(poly):
    return {rt.tree_string(t): sp.sstr(rt.K.to_sympy(v)) for t, v in poly.items()}


def certify_trees():
    exact = rt.flow_map({(): rt.ONE})
    all_trees = [t for n in range(1, 7) for t in rt.trees(n)]
    reference = {t: rt.K.convert(sp.Rational(1, rt.density(t) * rt.symmetry(t))) for t in all_trees}
    assert exact == reference
    base = rt.base_stages()[1]
    assert base == rt.independent_rk_coefficients()
    source = {}
    for j in range(2, 6):
        remaining = rt.add(rt.corrected_map(source), rt.scale(exact, -rt.ONE))
        source[j] = {t:v for t,v in remaining.items() if rt.order(t) == j+1}
    assert rt.corrected_map(source) == exact

    modified = {(): rt.ONE}
    for n in range(2, 7):
        defect = rt.add(base, rt.scale(rt.flow_map(modified), -rt.ONE))
        modified = rt.add(modified, {t:v for t,v in defect.items() if rt.order(t) == n})
    assert rt.flow_map(modified) == base
    m = {j: {t:v for t,v in modified.items() if rt.order(t) == j+1} for j in range(2,6)}
    assert m[2] == source[2] and m[3] == source[3]
    predicted4 = rt.add(m[4], rt.scale(rt.field_variation(m[2], m[2]), -rt.ONE))
    predicted5 = rt.add(m[5], rt.scale(rt.field_variation(m[2],m[3]), -rt.ONE),
                        rt.scale(rt.field_variation(m[3],m[2]), -rt.ONE),
                        rt.scale(rt.directional(m[2],m[2]), -rt.ONE/2))
    assert (predicted4,predicted5) == (source[4],source[5])
    archived = json.loads((Path(__file__).with_name('archived_sources.json')).read_text())
    for index, field in source.items():
        actual = {rt.tree_string(t): v for t,v in field.items()}
        expected = {r['tree']: rt.K.from_sympy(sp.sympify(r['coefficient'])) for r in archived[str(index)]}
        assert actual == expected
    inc = {j: rt.add(rt.corrected_map({j:source[j]}), rt.scale(base,-rt.ONE)) for j in source}
    assert rt.add(base,*inc.values()) == exact
    return dict(tree_counts=[len(rt.trees(n)) for n in range(1,7)],
                all_37_order_conditions=True, field_identities=True, archived_source_match=True,
                unscaled_ascending_tree_order=True,
                M={j:rows(m[j]) for j in m},F={j:rows(source[j]) for j in source},
                local_asc_increments={j:rows(i) for j,i in inc.items()}), m, source


def certify_scalar(m, source):
    def division(numerator, denominator, depth=7):
        coefficients = []
        for i in range(depth+1):
            rhs = numerator[i] if i < len(numerator) else rt.ZERO
            rhs -= sum((denominator[j]*coefficients[i-j] for j in range(1,min(i,len(denominator)-1)+1)),rt.ZERO)
            coefficients.append(rhs / denominator[0])
        return coefficients
    z = rt.ZERO
    one = rt.ONE
    d = rt.D
    rational = division([one,one/3,one/30], [one, -2*one/3,one/5,-one/30,one/360])
    base = division([one,one-2*d],[one,-2*d,d*d])
    chain = ()
    chains = {}
    for j in range(2,6):
        chain = () 
        for _ in range(j):
            chain = (chain,)
        chains[j] = chain
    scalar_m = {j:m[j][chains[j]] for j in chains}
    scalar_f = {j:source[j][chains[j]] for j in chains}
    increments = {}
    for j in scalar_f:
        increments[j] = [-scalar_f[j]*(n-j)*base[n-j] if n>=j+1 else z for n in range(8)]
    asc = [b+sum((v[n] for v in increments.values()),z) for n,b in enumerate(base)]
    diff = [a-r for a,r in zip(asc,rational)]
    assert all(v==z for v in diff[:7]) and diff[7]!=z
    assert increments[3][4] != z
    ser = lambda vv:[sp.sstr(rt.K.to_sympy(k)) for k in vv]
    return dict(scalar_direct_log={j:ser([v])[0] for j,v in scalar_m.items()},
                scalar_variational_sources={j:ser([v])[0] for j,v in scalar_f.items()},
                scalar_asc_increment={j:ser(v) for j,v in increments.items()},
                scalar_rational_g_zero_increments={1:ser([r-b for r,b in zip(rational,base)]),
                                                   2:ser([z]*8),3:ser([z]*8),4:ser([z]*8)},
                powers=list(range(8)),scalar_ASC_total_minus_rational=ser(diff))


if __name__ == '__main__':
    certificate, m, source = certify_trees()
    certificate.update(certify_scalar(m,source))
    dest = Path(__file__).with_name('certificate.json')
    dest.write_text(json.dumps(certificate, indent=2, ensure_ascii=False)+'\n')
    print('37 order conditions and all four source comparisons passed.')
    print('Scalar [z^7](ASC total minus rational sweep total):',certificate['scalar_ASC_total_minus_rational'][-1])
