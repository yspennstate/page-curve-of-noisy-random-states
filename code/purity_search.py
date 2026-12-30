"""Gradient ascent for d * Tr w_B^2 * Tr w_F^2 over isometries C^d -> B x F.

A value above 1 gives an isometry for which the order two entropies of B and F add up to less than ln d.
usage: python purity_search.py
"""
import numpy as np

rng = np.random.default_rng(7)


def parts(W, d, m, n):
    M = W.reshape(m, n, d).transpose(2, 0, 1)                # one m x n matrix for each input
    wb = sum(a @ a.conj().T for a in M) / d
    wf = sum(a.conj().T @ a for a in M) / d
    return M, wb, wf


def value(W, d, m, n):
    _, wb, wf = parts(W, d, m, n)
    return d * np.sum(np.abs(wb)**2) * np.sum(np.abs(wf)**2)


def retract(W):
    u, _, vh = np.linalg.svd(W, full_matrices=False)
    return u @ vh


def ascend(W, d, m, n, steps=1500):
    v, h = value(W, d, m, n), 0.3
    for _ in range(steps):
        M, wb, wf = parts(W, d, m, n)
        a, c = np.sum(np.abs(wb)**2), np.sum(np.abs(wf)**2)
        G = np.stack([wb @ x / a + x @ wf / c for x in M]).transpose(1, 2, 0).reshape(m * n, d) * 4 / d
        T = retract(W + h * G)
        w = value(T, d, m, n)
        if w > v + 1e-13:
            W, v, h = T, w, h * 1.3
        else:
            h *= 0.5
            if h < 1e-6:
                break
    return v, W


def start(d, m, n, kind):
    if kind == 'random':
        return retract(rng.normal(size=(m * n, d)) + 1j * rng.normal(size=(m * n, d)))
    if kind == 'sparse':
        Z = (rng.normal(size=(m * n, d)) + 1j * rng.normal(size=(m * n, d))) * (rng.random((m * n, d)) < 2.0 / (m * n))
        return retract(Z + 1e-3 * rng.normal(size=(m * n, d)))
    Z = np.zeros((m, n, d), dtype=complex)                   # 'mixed': keep a block of inputs, reset the others
    k = int(rng.integers(1, d))
    q = rng.uniform(0.2, 0.8)
    for a in range(d):
        Z[a % m, 0, a] += (1 - q)**0.5
        Z[0, 1 + a % (n - 1), a] += q**0.5 if a >= 0 else 0
    Z += 1e-2 * (rng.normal(size=Z.shape) + 1j * rng.normal(size=Z.shape)) * (rng.random(Z.shape) < k / d)
    return retract(Z.reshape(m * n, d))


if __name__ == '__main__':
    for d in range(3, 15):
        best = (0, None)
        for m, n in ((d, d + 1), (d + 1, d + 1), (2, d), ((d + 1) // 2, d // 2 + 1), (d, 2 * d)):
            for kind, count in (('random', 4), ('sparse', 8), ('mixed', 6)):
                for _ in range(count):
                    v, W = ascend(start(d, m, n, kind), d, m, n)
                    if v > best[0]:
                        best = (v, (m, n, kind))
        halves = (d + 2) * (d + 6) / (16 * d) if d % 2 == 0 else (d * d + 4 * d - 1)**2 / (16 * d**3)
        print('d %2d  largest found %.6f  at %s   the isometry that halves the levels: %.6f' % (d, best[0], best[1], halves), flush=True)
