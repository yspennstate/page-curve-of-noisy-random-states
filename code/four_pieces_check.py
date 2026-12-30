"""Four pieces per site: a holographic site whose copies violate monogamy of S_2 at every size.

Site: one reference qubit and four output qubits, W|r> = 2^(-1/2) sum_u |u, u, u+r, u+r>.
Everything is computed in exact rational arithmetic from the two code words.  Standard library only.
"""
import itertools
import math
from fractions import Fraction as Fr

N = 4
words = []                                   # the two code words as {bit string: amplitude * sqrt 2}
for r in (0, 1):
    words.append({(u, u, u ^ r, u ^ r): 1 for u in (0, 1)})


def a(S):
    """Tr (Tr_{complement of S} P)^2 for the projector P onto the code"""
    rho = {}
    for w in words:
        for x, p in w.items():
            for y, q in w.items():
                if all(x[i] == y[i] for i in range(N) if i not in S):
                    key = (tuple(x[i] for i in S), tuple(y[i] for i in S))
                    rho[key] = rho.get(key, Fr(0)) + Fr(p * q, 2)
    return sum(value * value for value in rho.values())


subsets = [s for k in range(N + 1) for s in itertools.combinations(range(N), k)]
table = {s: a(s) for s in subsets}


def entropy_units(S, ref):
    """S_2 / ln 2 of the pure five party state (reference and qubits)"""
    qubits = tuple(sorted(set(range(N)) - set(S))) if ref else tuple(S)
    return round(-math.log2(table[qubits] / 4))


# the tree: centre joined to the reference, to u (qubits 0,1) and to w (qubits 2,3), all weights one
tree = [('c', 'R'), ('c', 'u'), ('c', 'w'), ('u', 0), ('u', 1), ('w', 2), ('w', 3)]
for ref in (False, True):
    for S in subsets:
        inside = set(S) | ({'R'} if ref else set())
        cut = min(sum(side[x] != side[y] for x, y in tree)
                  for bits in itertools.product((False, True), repeat=3)
                  for side in [dict(zip('cuw', bits), **{'R': ref}, **{})]
                  for side in [{**side, **{q: q in inside for q in range(N)}}])
        assert cut == entropy_units(S, ref), (S, ref)
print('the site is the tree: all 32 entropies agree')


def purity(G, V):
    """average purity; G is a set of qubits of the first site, the other sites are outside it"""
    rest = tuple(sorted(set(range(N)) - set(G)))
    value = table[tuple(sorted(G))] * table[()] ** (V - 1) + table[rest] * table[(0, 1, 2, 3)] ** (V - 1)
    total = table[()] ** V + table[(0, 1, 2, 3)] ** V
    return Fr(value, total)


g1, g2, g3 = (2,), (1,), (3,)
for V in range(1, 11):
    x = Fr(1, 2 ** V)
    ratio = (purity(g1 + g2, V) * purity(g1 + g3, V) * purity(g2 + g3, V)
             / (purity(g1, V) * purity(g2, V) * purity(g3, V) * purity(g1 + g2 + g3, V)))
    assert ratio == (1 + 2 * x) ** 3 / ((1 + x) ** 2 * (1 + 4 * x))
    assert ratio > 1
    print('V=%2d  I3 = %.3e' % (V, math.log(ratio)))
print('I3 = ln[(1+2x)^3/((1+x)^2(1+4x))] with x = 2^-V, exactly, and positive')
