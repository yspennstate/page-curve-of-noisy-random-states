"""Checks of the exact average purity of a dressed random state and of what follows from it.

Sites of dimension d, an isometry W_i : C^d -> B_i x F_i on each, global noise t.  Legs are numbered B1 F1 B2 F2 ...
(1) the average of Tr rho_X^2, computed from the second moment of a Haar vector as a sum over a basis, against
    (1 - t^2/(D+1)) prod Tr s_{X_i}^2 + t^2 D/(D+1) prod Tr s_{Y_i}^2
(2) for d = 2: -ln of it against ln((D_t+1)/(e^z + D_t e^-z)) + sum of Bell pair terms
(3) for d = 2: subadditivity and monogamy over all disjoint groups of the legs and the environment
(4) the two block bounds on d alpha chi against random isometries, d = 2..9
(5) the isometry that splits the levels in half: d alpha chi = 1 at d = 6 and > 1 from d = 7

usage: python dressed_check.py
"""
from itertools import product
from math import exp, log, prod

import numpy as np

rng = np.random.default_rng(31)


def random_iso(d, m, n):
    q, _ = np.linalg.qr(rng.normal(size=(m * n, d)) + 1j * rng.normal(size=(m * n, d)))
    return q.reshape(m, n, d)


def marginals(w):
    """purities of the four parts of one site: nothing, B, F, both"""
    d = w.shape[2]
    b = np.einsum('ifa,jfa->ij', w, w.conj()) / d
    f = np.einsum('ifa,iga->fg', w, w.conj()) / d
    return [1.0, float(np.sum(np.abs(b)**2)), float(np.sum(np.abs(f)**2)), 1 / d]


def brute(isos, mask, t):
    """E Tr rho_X^2 from E (psi psi+)^{(x)2} = (1 + swap) / D(D+1), no use of the product structure"""
    V = len(isos)
    d = isos[0].shape[2]
    D = d**V
    dims = []
    table = np.ones((1, 1), dtype=complex)
    for w in isos:
        dims += [w.shape[0], w.shape[1]]
        table = np.kron(table, w.reshape(-1, d))
    vecs = table.T.reshape([D] + dims)                       # image of every basis vector
    keep = [1 + a for a in range(2 * V) if mask >> a & 1]
    rest = [1 + a for a in range(2 * V) if not mask >> a & 1]
    size = int(np.prod([dims[a - 1] for a in keep], initial=1))
    mats = vecs.transpose([0] + keep + rest).reshape(D, size, -1)
    total = mats.conj().swapaxes(1, 2) @ mats                # M_a^+ M_a
    left = total.sum(axis=0)
    right = sum(m @ m.conj().T for m in mats)                # sum M_b M_b^+
    cross = np.sum(np.abs(left)**2).real                     # sum_ab Tr M_a M_b^+ M_b M_a^+
    avg = right / D                                          # average rho_X
    direct = np.trace(right @ right).real                    # sum_ab Tr M_a M_a^+ M_b M_b^+
    pure = (direct + cross) / (D * (D + 1))
    return t * t * pure + (1 - t * t) * np.trace(avg @ avg).real


def formula(tables, mask, t):
    V = len(tables)
    d = round(1 / tables[0][3])
    D = d**V
    parts = [(mask >> 2 * i) & 3 for i in range(V)]
    px = prod(tb[p] for tb, p in zip(tables, parts))
    py = prod(tb[3 - p] for tb, p in zip(tables, parts))
    return (1 - t * t / (D + 1)) * px + t * t * D / (D + 1) * py


def weights(tables):
    """leg weights and Bell pair weights of the qubit theorem"""
    x, beta = [], []
    for tb in tables:
        a, c = tb[1], tb[2]
        x += [0.5 * log(2 * c / a), 0.5 * log(2 * a / c)]
        beta.append(-0.5 * log(2 * a * c))
    return x, beta


def split_form(tables, mask, t):
    V = len(tables)
    Dt = (2**V + 1) / t**2 - 1
    x, beta = weights(tables)
    z = sum(x[a] for a in range(2 * V) if mask >> a & 1)
    cut = sum(b for i, b in enumerate(beta) if ((mask >> 2 * i) & 3) in (1, 2))
    return log((Dt + 1) / (exp(z) + Dt * exp(-z))) + cut


def inequalities(S, parties):
    """smallest slack of subadditivity and monogamy over all disjoint non-empty groups"""
    worst = [np.inf, np.inf]
    for owner in product(range(4), repeat=parties):
        A, B, C = (sum(1 << i for i in range(parties) if owner[i] == g) for g in (1, 2, 3))
        if A and B:
            worst[0] = min(worst[0], S[A] + S[B] - S[A | B])
        if A and B and C:
            worst[1] = min(worst[1], S[A | B] + S[B | C] + S[A | C] - S[A] - S[B] - S[C] - S[A | B | C])
    return worst


def block_bounds(p, d):
    """the bounds on alpha and chi from the eigenvalues p (decreasing) of the state of the first piece"""
    def q(y):
        j = np.floor(d * y + 1e-12)
        return j / d**2 + (y - j / d)**2
    large = p[p > 1 / d + 1e-12]
    l, xi = len(large), max(0.0, 1 - large.sum())
    alpha = np.sum(large**2) + q(xi)
    chi = np.sum(q(large)) + 2 / d * np.sum(np.arange(l) * large) + 2 * l * xi / d + xi * xi
    return float(alpha), float(chi)


if __name__ == '__main__':
    for d, m, n, V in ((2, 2, 2, 3), (2, 3, 4, 3), (3, 3, 2, 3)):
        isos = [random_iso(d, m, n) for _ in range(V)]
        tables = [marginals(w) for w in isos]
        for t in (1.0, 0.6):
            gap = max(abs(brute(isos, x, t) / formula(tables, x, t) - 1) for x in range(4**V))
            extra = ''
            if d == 2:
                split = max(abs(-log(formula(tables, x, t)) - split_form(tables, x, t)) for x in range(4**V))
                S = [-log(formula(tables, x, t)) for x in range(4**V)]
                S = S + [S[4**V - 1 - x] for x in range(4**V)]           # the environment is the last party
                sa, mmi = inequalities(S, 2 * V + 1)
                extra = '  split form gap %.1e  subadditivity %.1e  monogamy %.1e' % (split, sa, mmi)
            print('d %d B %d F %d V %d t %.1f  relative gap %.1e%s' % (d, m, n, V, t, gap, extra), flush=True)
    worst = 0
    for trial in range(20000):
        w = random_iso(2, int(rng.integers(1, 6)), int(rng.integers(2, 6)))
        tb = marginals(w)
        worst = max(worst, 2 * tb[1] * tb[2])
    print('largest 2 Tr s_B^2 Tr s_F^2 over 20000 random isometries: %.6f' % worst)
    worst = [np.inf, np.inf]
    for trial in range(20000):
        d = int(rng.integers(2, 10))
        m, n = int(rng.integers(1, d + 2)), int(rng.integers(1, d + 2))
        if m * n < d:
            continue
        if trial % 2:
            w = random_iso(d, m, n)
        else:                                            # sparse isometries, near the extreme cases
            w = np.zeros((m * n, d))
            w[rng.permutation(m * n)[:d], np.arange(d)] = 1
            w = w.reshape(m, n, d).astype(complex)
        tb = marginals(w)
        p = np.linalg.eigvalsh(np.einsum('ifa,jfa->ij', w, w.conj()) / d)[::-1].clip(0)
        worst[0] = min(worst[0], block_bounds(p, d)[0] - tb[1])
        worst[1] = min(worst[1], block_bounds(p, d)[1] - tb[2])
    print('smallest slack of the bounds on alpha and chi: %.1e %.1e' % tuple(worst))
    for d in range(2, 15):
        r = (d + 1) // 2
        w = np.zeros((r, d - r + 1, d), dtype=complex)
        for a in range(d):
            w[(a, 0, a) if a < r else (0, a - r + 1, a)] = 1
        tb = marginals(w)
        exact = (d + 2) * (d + 6) / (16 * d) if d % 2 == 0 else (d * d + 4 * d - 1)**2 / (16 * d**3)
        print('%2d levels, halves: d alpha chi = %.6f (formula %.6f)' % (d, d * tb[1] * tb[2], exact))

    # three copies of every qubit: I_3 of the three copies of a set A is the entropy of psi on A
    n, k = 4, 2
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    psi /= np.linalg.norm(psi)
    big = np.zeros(8**n, dtype=complex)                  # legs: copies 1, 2, 3 of each site in turn
    for a in range(2**n):
        big[sum(7 * ((a >> i) & 1) << (3 * i) for i in range(n))] = psi[a]
    big = big.reshape([2] * (3 * n))                     # axis j holds leg 3n-1-j

    def entropy(legs):
        keep = [3 * n - 1 - leg for leg in legs]
        rest = [j for j in range(3 * n) if j not in keep]
        m = big.transpose(keep + rest).reshape(2**len(keep), -1)
        e = np.linalg.svd(m, compute_uv=False)**2
        e = e[e > 1e-15]
        return float(-np.sum(e * np.log(e)))

    parties = [[3 * i + c for i in range(k)] for c in range(3)]
    A, B, C = parties
    i3 = entropy(A) + entropy(B) + entropy(C) - entropy(A + B) - entropy(A + C) - entropy(B + C) + entropy(A + B + C)
    sA = np.linalg.svd(psi.reshape(-1, 2**k), compute_uv=False)**2
    print('three copies: I_3 = %.12f, entropy of psi on the two sites %.12f' % (i3, float(-np.sum(sA * np.log(sA)))))
