"""Random states of V qubits with exactly n ones, depolarising noise on every qubit, against the two sum formula.

The thermal state of one site is diag(1 - n/V, n/V).  usage: python charge_check.py
"""
import time

import numpy as np

V, p = 10, 0.05
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)
KRAUS = [np.sqrt(1 - p) * np.eye(2), np.sqrt(p / 3) * X, np.sqrt(p / 3) * 1j * X @ Z, np.sqrt(p / 3) * Z]


def entropy(m):
    w = np.linalg.eigvalsh(m)
    w = w[w > 1e-14]
    return float(-(w * np.log(w)).sum())


def numbers(n):
    """output entropy, entropy of the environment and entropy of the input, one site"""
    tau = np.diag([1 - n / V, n / V])
    h = entropy(sum(k @ tau @ k.conj().T for k in KRAUS))
    g = entropy(np.array([[np.trace(k @ tau @ l.conj().T) for l in KRAUS] for k in KRAUS]))
    return h, g, entropy(tau)


def outputs(n):
    rng = np.random.default_rng(5 + n)
    idx = [x for x in range(2**V) if bin(x).count('1') == n]
    psi = np.zeros(2**V, dtype=complex)
    psi[idx] = rng.normal(size=len(idx)) + 1j * rng.normal(size=len(idx))
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    for site in range(V):
        a, b = 2**site, 2**(V - site - 1)
        old = rho.reshape(a, 2, b, a, 2, b)
        new = np.zeros_like(old)
        for k in KRAUS:
            for i, j, l, m in np.ndindex(2, 2, 2, 2):
                if k[i, j] and k[l, m]:
                    new[:, i, :, :, l, :] += k[i, j] * np.conj(k[l, m]) * old[:, j, :, :, m, :]
        rho = new.reshape(2**V, 2**V)
    return rho


def curve(n):
    rho = outputs(n)
    out = []
    for v in range(1, V + 1):
        a, b = 2**v, 2**(V - v)
        out.append(entropy(np.einsum('ikjk->ij', rho.reshape(a, b, a, b))))
    return np.array(out)


if __name__ == '__main__':
    for n in (5, 3, 1):
        t0 = time.time()
        h, g, u = numbers(n)
        s = curve(n)
        v = np.arange(1, V + 1)
        mu = np.minimum(v * h, (V - v) * u + v * g)
        print('n %d: h %.4f g %.4f u %.4f   largest gap %.3f bits (%.0f s)'
              % (n, h, g, u, np.max(np.abs(mu - s)) / np.log(2), time.time() - t0))
        print('   entropy', np.round(s / np.log(2), 3))
        print('   formula', np.round(mu / np.log(2), 3), flush=True)
