"""Largest value of d * Tr w_B^2 * Tr w_F^2 over isometries W: C^d -> B x F, w the marginals of W W^+/d.

Random starts and hill climbing.  A value above 1 means the Renyi-2 entropies of B and F add up to less than ln d."""
import numpy as np

rng = np.random.default_rng(12)


def value(z, d, m, n):
    q, _ = np.linalg.qr(z)
    t = q.reshape(m, n, d)
    wb = np.einsum('ifa,jfa->ij', t, t.conj()) / d
    wf = np.einsum('ifa,iga->fg', t, t.conj()) / d
    return d * np.sum(np.abs(wb)**2) * np.sum(np.abs(wf)**2)


def climb(d, m, n, starts=60, steps=1500):
    best = 0
    for _ in range(starts):
        z = rng.normal(size=(m * n, d)) + 1j * rng.normal(size=(m * n, d))
        z *= rng.random(z.shape) < rng.uniform(0.2, 1)
        z += 1e-9 * rng.normal(size=z.shape)
        v, h = value(z, d, m, n), 0.5
        for _ in range(steps):
            y = z + h * (rng.normal(size=z.shape) + 1j * rng.normal(size=z.shape)) * (rng.random(z.shape) < 0.3)
            w = value(y, d, m, n)
            if w > v:
                z, v = y, w
            else:
                h = h * 0.995 if h > 1e-3 else 0.5
        best = max(best, v)
    return best


if __name__ == '__main__':
    for d, m, n in ((2, 2, 2), (2, 3, 3), (2, 4, 4), (2, 2, 6), (3, 3, 3), (4, 4, 4)):
        print(d, m, n, '%.6f' % climb(d, m, n, 25, 800), flush=True)
