"""Entropies of a Haar state of V qubits behind noise on every qubit, against the large size formula.

S(A) should approach min(v h, (V - v) ln 2 + v g) for |A| = v, h = S(Phi(1/2)), g = S of the Choi state; the second
Renyi entropy the same with the Renyi-2 entropies.  Exact density matrices, so only small V.

usage: python noisy_page.py
"""
from math import log

import numpy as np

rng = np.random.default_rng(1227)
PAULIS = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]


def depolarising(p):
    return [np.sqrt(1 - p) * PAULIS[0]] + [np.sqrt(p / 3) * s for s in PAULIS[1:]]


def damping(g):
    return [np.array([[1, 0], [0, (1 - g)**0.5]]), np.array([[0, g**0.5], [0, 0]])]


def entropy(m, order=1):
    w = np.linalg.eigvalsh(m)
    w = w[w > 1e-14]
    return float(-(w * np.log(w)).sum()) if order == 1 else float(-np.log((w**2).sum()))


def channel_numbers(kraus, order=1):
    out = sum(k @ k.conj().T for k in kraus) / 2
    choi = sum(np.outer(k.reshape(4), k.reshape(4).conj()) for k in kraus) / 2
    return entropy(out, order), entropy(choi, order)


def noisy_state(V, kraus):
    psi = rng.normal(size=2**V) + 1j * rng.normal(size=2**V)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj()).reshape([2] * (2 * V))
    for site in range(V):
        new = 0
        for k in kraus:
            y = np.moveaxis(np.tensordot(k, rho, axes=(1, site)), 0, site)
            new = new + np.moveaxis(np.tensordot(k.conj(), y, axes=(1, V + site)), 0, V + site)
        rho = new
    return rho.reshape(2**V, 2**V)


def reduced(rho, v, V):
    """state of the first v qubits"""
    a, b = 2**v, 2**(V - v)
    return np.einsum('ikjk->ij', rho.reshape(a, b, a, b))


def formula(v, V, h, g):
    return min(v * h, (V - v) * log(2) + v * g)


if __name__ == '__main__':
    for V in (6, 8, 10):
        for name, kraus in (('depolarising 0.05', depolarising(0.05)), ('depolarising 0.25', depolarising(0.25)),
                            ('damping 0.2', damping(0.2))):
            rho = noisy_state(V, kraus)
            for order in (1, 2):
                h, g = channel_numbers(kraus, order)
                got = [entropy(reduced(rho, v, V), order) for v in range(1, V + 1)]
                want = [formula(v, V, h, g) for v in range(1, V + 1)]
                print('V %2d %-17s order %d  h-g %+.3f  worst gap %.3f  peak at %d (formula %d)  S(V) %.3f (%.3f)'
                      % (V, name, order, h - g, max(abs(x - y) for x, y in zip(got, want)),
                         1 + int(np.argmax(got)), 1 + int(np.argmax(want)), got[-1], want[-1]), flush=True)
