"""Exact certificate for d * alpha * chi <= 1, d = 2..6 (for d = 7 cells fail, as they must).

p_1 >= ... >= p_s > 1/d are the large eigenvalues of the output state and x the mass of the others.  With
h(y) = j/d^2 + (y - j/d)^2 on [j/d, (j+1)/d] the block bounds are

    alpha <= sum p_b^2 + h(x),      chi <= sum h(p_b) + (2/d) sum_{b<c} p_c + 2 s x / d + x^2 .

On a cell p_b = (j_b + y_b)/d, x = (k + z)/d, with y, z in [0,1], y ordered where j agrees, sum y + z = r, both are
quadratics.  Triangulate the cell and show that every Bernstein coefficient of d*alpha*chi (degree 4) is at most 1,
subdividing where needed.  All arithmetic on the certificate is rational.
"""
import sys
from fractions import Fraction as Fr
from itertools import combinations, combinations_with_replacement, product
from math import factorial

import numpy as np
from scipy.spatial import ConvexHull, Delaunay


def compositions(total, parts):
    if parts == 1:
        yield (total,)
        return
    for i in range(total + 1):
        for rest in compositions(total - i, parts - 1):
            yield (i,) + rest


def cells(d):
    for s in range(1, d):
        for js in combinations_with_replacement(range(d - 1, 0, -1), s):     # non-increasing
            for k in range(0, d - sum(js) + 1):
                r = d - sum(js) - k
                if 0 <= r <= s + 1:
                    yield s, js, k, r


def vertices(s, js, r):
    groups = []
    for b in range(s):
        if b and js[b] == js[b - 1]:
            groups[-1].append(b)
        else:
            groups.append([b])
    choices = [[(one, tie) for one in range(len(g) + 1) for tie in range(len(g) - one + 1)] for g in groups]
    out = set()
    for pick in product(*choices):
        ties = [i for i, (_, tie) in enumerate(pick) if tie]
        if len(ties) > 1:
            continue
        for z in (0, 1):
            left = r - z - sum(one for one, _ in pick)
            y = [Fr(0)] * s
            for g, (one, tie) in zip(groups, pick):
                for b in g[:one]:
                    y[b] = Fr(1)
            if not ties:
                if left != 0:
                    continue
            else:
                i = ties[0]
                one, tie = pick[i]
                c = Fr(left, tie)
                if not 0 < c < 1:
                    continue
                for b in groups[i][one:one + tie]:
                    y[b] = c
            out.add(tuple(y) + (Fr(z),))
    return sorted(out)


def simplices(verts):
    """triangulation of the convex hull of the vertices"""
    A = np.array([[float(c) for c in v] for v in verts])
    if len(verts) == 1:
        return [verts]
    B = A - A[0]
    _, sing, vh = np.linalg.svd(B, full_matrices=False)
    dim = int((sing > 1e-9).sum())
    C = B @ vh[:dim].T
    if dim == 1:
        order = np.argsort(C[:, 0])
        return [[verts[i], verts[j]] for i, j in zip(order[:-1], order[1:])]
    out = []
    for simplex in Delaunay(C, qhull_options='Qbb Qc Qz').simplices:
        E = C[simplex[1:]] - C[simplex[0]]
        if abs(np.linalg.det(E)) > 1e-9:
            out.append([verts[i] for i in simplex])
    total = sum(abs(np.linalg.det(np.array([C[verts.index(v)] for v in S[1:]]) - C[verts.index(S[0])])) for S in out)
    total /= factorial(dim)
    assert abs(total - ConvexHull(C).volume) < 1e-9 * max(1.0, total), 'the simplices do not fill the cell'
    return out


def top_bernstein(S, d, s, js, k):
    """largest Bernstein coefficient of d*alpha*chi on the simplex S"""
    n = len(S)
    zero = tuple([0] * n)

    def lin(values):                                  # linear form in the barycentric coordinates
        return {tuple(1 if j == i else 0 for j in range(n)): Fr(v) for i, v in enumerate(values) if v}

    def add(*terms):
        out = {}
        for c, p in terms:
            for key, v in p.items():
                out[key] = out.get(key, 0) + c * v
        return out

    def mul(p, q):
        out = {}
        for a, u in p.items():
            for b, v in q.items():
                key = tuple(i + j for i, j in zip(a, b))
                out[key] = out.get(key, 0) + u * v
        return out

    W = lin([1] * n)
    W2 = mul(W, W)
    y = [lin([v[b] for v in S]) for b in range(s)]
    z = lin([v[s] for v in S])
    p = [add((Fr(js[b], d), W), (Fr(1, d), y[b])) for b in range(s)]
    x = add((Fr(k, d), W), (Fr(1, d), z))
    hx = add((Fr(k, d * d), W2), (Fr(1, d * d), mul(z, z)))
    alpha = add((1, hx), *[(1, mul(p[b], p[b])) for b in range(s)])
    chi = add((1, mul(x, x)), (Fr(2 * s, d), mul(x, W)),
              *[(Fr(js[b], d * d), W2) for b in range(s)],
              *[(Fr(1, d * d), mul(y[b], y[b])) for b in range(s)],
              *[(Fr(2 * b, d), mul(p[b], W)) for b in range(s)])
    F = mul(alpha, chi)
    best = Fr(0)
    for a in compositions(4, n):
        multi = factorial(4)
        for i in a:
            multi //= factorial(i)
        best = max(best, d * F.get(a, Fr(0)) / multi)
    return best


def certify(S, d, s, js, k, limit=20000):
    stack, count = [(S, 0)], 0
    while stack:
        S, depth = stack.pop()
        count += 1
        if top_bernstein(S, d, s, js, k) <= 1:
            continue
        if count > limit or depth > 30 or len(S) == 1:
            return False, count, [float(sum(v[i] for v in S) / len(S)) for i in range(s + 1)]
        _, i, j = max((sum((a - b)**2 for a, b in zip(S[i], S[j])), i, j) for i, j in combinations(range(len(S)), 2))
        mid = tuple((a + b) / 2 for a, b in zip(S[i], S[j]))
        stack += [([mid if m == i else v for m, v in enumerate(S)], depth + 1),
                  ([mid if m == j else v for m, v in enumerate(S)], depth + 1)]
    return True, count, None


if __name__ == '__main__':
    for d in [int(a) for a in sys.argv[1:]] or [2, 3, 4, 5, 6, 7]:
        boxes = ncells = 0
        bad = []
        for s, js, k, r in cells(d):
            verts = vertices(s, js, r)
            if not verts:
                continue
            ncells += 1
            for S in simplices(verts):
                ok, count, where = certify(S, d, s, js, k)
                boxes += count
                if not ok:
                    bad.append((s, js, k, r, where))
                    break
        print('d %d: %d cells, %d simplices examined, %d failures %s' % (d, ncells, boxes, len(bad), bad[:3]), flush=True)
