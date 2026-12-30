"""The 25 figures of the paper on the Page curve of a noisy random state.

usage: python noisy_page_figs.py [name ...]     (all figures if none is named)
"""
import os
import sys
from functools import lru_cache
from math import log, sqrt

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import noisy_page as N

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'fig')
os.makedirs(OUT, exist_ok=True)
PREVIEW = os.environ.get('PREVIEW', OUT)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'lines.linewidth': 1.0})
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = '#1f5fa8', '#d9822b', '#2e8b57', '#b33a3a', '#6f4a9e', '#999999'
COLS = [BLUE, ORANGE, GREEN, RED, PURPLE, GREY]
LN2 = log(2)
A = np.linspace(0, 1, 401)
FIGS = {}


def figure(fn):
    FIGS[fn.__name__] = fn
    return fn


def new(w=5, h=2.8, n=1):
    return plt.subplots(1, n, figsize=(w, h))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(PREVIEW, 'p5_' + name + '.png'), dpi=60, bbox_inches='tight')
    plt.close(fig)


def H(*probs):
    return -sum(x * log(x) for x in probs if x > 0)


def renyi(*probs):
    return -log(sum(x * x for x in probs))


def numbers(kind, p, order=1, d=2):
    """(h, g): output entropy of the maximally mixed input and entropy of the environment"""
    f = H if order == 1 else renyi
    if kind == 'depolarising':                       # probability p of one of the d^2 - 1 errors
        return log(d), f(1 - p, *[p / (d * d - 1)] * (d * d - 1))
    if kind == 'dephasing':
        return LN2, f(1 - p, p)
    if kind == 'damping':
        return f((1 + p) / 2, (1 - p) / 2), f(p / 2, 1 - p / 2)
    if kind == 'erasure':
        return (f(*[(1 - p) / d] * d, p), f(*[p / d] * d, 1 - p))
    raise ValueError(kind)


def curve(a, h, g, d=2):
    return np.minimum(a * h, (1 - a) * log(d) + a * g)


def kink(h, g, d=2):
    return log(d) / (log(d) + h - g) if h > g else np.nan


def threshold(kind, order, d=2):
    lo, hi = 1e-9, (1 - 1 / d**2) if kind == 'depolarising' else 1 - 1e-9
    for _ in range(80):
        mid = (lo + hi) / 2
        h, g = numbers(kind, mid, order, d)
        lo, hi = (mid, hi) if h > g else (lo, mid)
    return lo


KRAUS = {'depolarising': N.depolarising, 'damping': N.damping}


@lru_cache(maxsize=None)
def exact(kind, p, V, seed=0):
    """vN and Renyi-2 entropies of the first v sites of one random state behind the noise"""
    N.rng = np.random.default_rng(1000 + seed)
    rho = N.noisy_state(V, KRAUS[kind](p))
    out = []
    for v in range(1, V + 1):
        w = np.linalg.eigvalsh(N.reduced(rho, v, V))
        w = w[w > 1e-14]
        out.append((float(-(w * np.log(w)).sum()), float(-np.log((w**2).sum()))))
    return np.array([(0.0, 0.0)] + out)


def purity_formula(v, V, kind, p):
    """-ln of the average purity of v of V qubits, exact at every size"""
    h, g = numbers(kind, p, 2)
    D = 2.0**V
    return -np.log(D / (D + 1) * (np.exp(-v * h) + 2.0**(-(V - v)) * np.exp(-v * g)))


# ---------------------------------------------------------------- diagrams
def disc(ax, x, y, text, colour='black', size=0.09, fill='white'):
    ax.add_patch(plt.Circle((x, y), size, fc=fill, ec=colour, lw=1, zorder=3))
    ax.text(x, y, text, ha='center', va='center', zorder=4, fontsize=8)


def edge(ax, a, b, colour=GREY, text=None, width=1.0, offset=(0, 0), style='-'):
    ax.plot([a[0], b[0]], [a[1], b[1]], color=colour, lw=width, ls=style, zorder=1)
    if text:
        ax.text((a[0] + b[0]) / 2 + offset[0], (a[1] + b[1]) / 2 + offset[1], text, color=colour, fontsize=8,
                ha='center', va='center')


def blank(ax, xl, yl):
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_aspect('equal')
    ax.axis('off')


@figure
def setup():
    fig, ax = new(5, 2.4)
    ax.add_patch(plt.Rectangle((0.1, 0.1), 3.8, 0.4, fc='#e8eef7', ec=BLUE))
    ax.text(2.0, 0.3, r'random pure state $\psi$ of $V$ sites', ha='center', va='center')
    for k in range(6):
        x = 0.45 + 0.62 * k
        edge(ax, (x, 0.5), (x, 0.95), 'black')
        ax.add_patch(plt.Rectangle((x - 0.2, 0.95), 0.4, 0.3, fc='#fbeedd', ec=ORANGE))
        ax.text(x, 1.1, r'$\Phi_%d$' % (k + 1), ha='center', va='center')
        edge(ax, (x, 1.25), (x, 1.65), 'black')
        edge(ax, (x + 0.2, 1.1), (x + 0.3, 1.45), RED, style=':')
        ax.text(x, 1.77, r'$B_%d$' % (k + 1), ha='center', va='center')
        ax.text(x + 0.33, 1.52, r'$F_%d$' % (k + 1), ha='center', va='center', color=RED, fontsize=7)
    ax.plot([0.25, 2.5], [1.95, 1.95], color=GREEN, lw=2)
    ax.text(1.4, 2.08, r'region $A$', color=GREEN, ha='center')
    blank(ax, (0, 4.2), (0, 2.2))
    save(fig, 'setup')


@figure
def triangle():
    fig, ax = new(5, 2.3)
    R, B, F = (0.2, 0.3), (1.6, 1.7), (3.0, 0.3)
    edge(ax, R, B, BLUE, r'$x=\frac{1}{2} I(R{:}B)$', 1.6, (-0.55, 0.1))
    edge(ax, R, F, RED, r'$y=\frac{1}{2} I(R{:}F)$', 1.6, (0, -0.17))
    edge(ax, B, F, PURPLE, r'$\beta=\frac{1}{2} I(B{:}F)$', 1.6, (0.55, 0.1))
    disc(ax, *R, r'$R$', size=0.16)
    disc(ax, *B, r'$B$', size=0.16)
    disc(ax, *F, r'$F$', size=0.16)
    blank(ax, (-0.6, 3.8), (-0.1, 1.95))
    save(fig, 'triangle')


def star(ax, chosen=()):
    """the glued graph of three sites; chosen is a set of boundary labels such as 'B1'"""
    c = (2.0, 0.55)
    for k in range(3):
        B, F = (0.15 + 1.35 * k, 1.85), (1.0 + 1.35 * k, 1.85)
        edge(ax, B, c, BLUE, width=1.6)
        edge(ax, F, c, RED, width=1.0)
        edge(ax, B, F, PURPLE, width=1.0, style='--')
        for pos, name in ((B, 'B'), (F, 'F')):
            label = '%s%d' % (name, k + 1)
            disc(ax, *pos, r'$%s_%d$' % (name, k + 1), size=0.17, fill='#dff0e4' if label in chosen else 'white')
    disc(ax, *c, '', size=0.14, fill='#222222')
    blank(ax, (-0.1, 4.1), (0.2, 2.45))


@figure
def bulk():
    fig, ax = new(4.8, 2.6)
    star(ax)
    ax.text(2.25, 0.5, 'centre', va='center', fontsize=8)
    ax.text(0.6, 1.2, r'$x_1$', color=BLUE)
    ax.text(1.74, 1.45, r'$y_1$', color=RED)
    ax.text(0.57, 1.97, r'$\beta_1$', color=PURPLE, ha='center')
    save(fig, 'bulk')


@figure
def cuts():
    fig, axes = new(6.6, 2.5, 2)
    chosen = ('B1', 'F1', 'B2')
    for ax, inside, title in zip(axes, (False, True), (r'centre outside: $\sum_i S(X_i)$',
                                                        r'centre inside: $\sum_i S(Y_i)$')):
        star(ax, chosen)
        if inside:
            ax.plot([-0.08, 1.75, 2.45, 2.45, 1.6, -0.08, -0.08], [2.12, 2.12, 1.0, 0.33, 0.33, 1.6, 2.12],
                    color=GREEN, lw=1.6)
        else:
            ax.plot([-0.08, 1.75, 1.75, -0.08, -0.08], [1.6, 1.6, 2.12, 2.12, 1.6], color=GREEN, lw=1.6)
        ax.set_title(title, fontsize=8)
    save(fig, 'cuts')


def haar_dressed(V, isos, rng):
    """state vector of one random state of V sites with an isometry C^2 -> C^2 x C^2 on every site"""
    psi = rng.normal(size=[2] * V) + 1j * rng.normal(size=[2] * V)
    psi /= np.linalg.norm(psi)
    for i in range(V):
        psi = np.moveaxis(np.tensordot(isos[i], psi, axes=(1, i)), 0, i)
    return psi.reshape([2] * (2 * V))                    # axes B1 F1 B2 F2 ...


def region_entropy(state, mask, order=1):
    n = state.ndim
    keep = [a for a in range(n) if mask >> a & 1]
    rest = [a for a in range(n) if not mask >> a & 1]
    m = state.transpose(keep + rest).reshape(2**len(keep), -1)
    w = np.linalg.svd(m, compute_uv=False)**2
    w = w[w > 1e-14]
    return float(-(w * np.log(w)).sum()) if order == 1 else float(-np.log((w**2).sum()))


def site_table(iso, order=1):
    """entropies of the four parts of one site: nothing, B, F, both"""
    t = iso.reshape(2, 2, 2) / sqrt(2)                   # B F R
    f = H if order == 1 else renyi

    def ent(m):
        return f(*[x for x in np.linalg.svd(m, compute_uv=False)**2 if x > 1e-15])
    return [0.0, ent(t.reshape(2, 4)), ent(t.transpose(1, 0, 2).reshape(2, 4)), ent(t.reshape(4, 2))]


def two_sums(tables, mask):
    V = len(tables)
    parts = [(mask >> 2 * i) & 3 for i in range(V)]
    return (sum(t[p] for t, p in zip(tables, parts)), sum(t[3 - p] for t, p in zip(tables, parts)))


def random_iso(rng):
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    return q[:, :2]


@lru_cache(maxsize=None)
def regions(V, seed=3):
    rng = np.random.default_rng(seed)
    isos = [random_iso(rng) for _ in range(V)]
    state = haar_dressed(V, isos, rng)
    tables = [site_table(w) for w in isos]
    out = []
    for mask in range(1, 2**(2 * V) - 1):
        out.append((min(two_sums(tables, mask)), region_entropy(state, mask)))
    return np.array(out)


@figure
def allregions():
    fig, ax = new(4.4, 3.2)
    for V, col in ((6, BLUE), (4, ORANGE)):
        data = regions(V) / LN2
        ax.plot(data[:, 0], data[:, 1], '.', ms=2, color=col, label=r'$V=%d$' % V, rasterized=True)
    top = data.max()
    top = (regions(6) / LN2).max()
    ax.plot([0, top], [0, top], color='black', lw=0.7)
    ax.set_xlabel('smaller of the two sums, bits')
    ax.set_ylabel('entropy of the region, bits')
    ax.legend()
    save(fig, 'allregions')


# ---------------------------------------------------------------- the curve
@figure
def curves():
    fig, ax = new()
    for p, col in zip((0.0, 0.05, 0.12, 0.1893, 0.3), COLS):
        h, g = numbers('depolarising', p)
        ax.plot(A, curve(A, h, g) / LN2, color=col, label=r'$p=%g$' % p)
    ax.set_xlabel(r'fraction $a$ of the sites')
    ax.set_ylabel(r'$S/(V\ln 2)$')
    ax.legend()
    save(fig, 'curves')


@figure
def branches():
    fig, ax = new()
    h, g = numbers('depolarising', 0.05)
    ax.plot(A, A * h / LN2, color=BLUE, ls='--', label=r'$a\,h$')
    ax.plot(A, ((1 - A) * LN2 + A * g) / LN2, color=RED, ls='--', label=r'$(1-a)\ln d+a\,g$')
    ax.plot(A, curve(A, h, g) / LN2, color='black', lw=2, label='the smaller of the two')
    ax.axvline(kink(h, g), color=GREY, lw=0.6)
    ax.set_xlabel(r'fraction $a$ of the sites')
    ax.set_ylabel(r'$S/(V\ln 2)$')
    ax.legend()
    save(fig, 'branches')


@figure
def channel():
    fig, ax = new()
    ps = np.linspace(0, 0.5, 201)
    ax.plot(ps, [numbers('depolarising', p)[0] / LN2 for p in ps], color=BLUE, label=r'$h$, output')
    ax.plot(ps, [numbers('depolarising', p)[1] / LN2 for p in ps], color=RED, label=r'$g$, environment')
    ax.axvline(threshold('depolarising', 1), color=GREY, lw=0.6)
    ax.set_xlabel(r'depolarising rate $p$')
    ax.set_ylabel('bits')
    ax.legend()
    save(fig, 'channel')


@figure
def weights():
    fig, axes = new(6.4, 2.5, 2)
    for ax, kind, label, top in zip(axes, ('depolarising', 'damping'), ('rate $p$', r'rate $\gamma$'), (0.75, 1.0)):
        ps = np.linspace(0, top, 201)
        vals = np.array([numbers(kind, p) for p in ps])
        h, g = vals[:, 0], vals[:, 1]
        ax.plot(ps, (LN2 + h - g) / 2 / LN2, color=BLUE, label=r'$x$')
        ax.plot(ps, (LN2 - h + g) / 2 / LN2, color=RED, label=r'$y$')
        ax.plot(ps, (h + g - LN2) / 2 / LN2, color=PURPLE, label=r'$\beta$')
        ax.set_title(kind, fontsize=9)
        ax.set_xlabel(label)
        ax.legend()
    axes[0].set_ylabel('bits')
    save(fig, 'weights')


# ---------------------------------------------------------------- the Page point
@figure
def point():
    fig, ax = new()
    ps = np.linspace(0, 0.35, 351)
    for order, col, label in ((1, BLUE, 'von Neumann'), (2, ORANGE, 'second Rényi')):
        ax.plot(ps, [kink(*numbers('depolarising', p, order)) for p in ps], color=col, label=label)
        ax.axvline(threshold('depolarising', order), color=col, lw=0.6, ls=':')
    ax.set_xlabel(r'depolarising rate $p$')
    ax.set_ylabel(r'Page point $a_*$')
    ax.set_ylim(0.45, 1.02)
    ax.legend()
    save(fig, 'point')


@figure
def points():
    fig, ax = new()
    ps = np.linspace(0, 1, 401)
    for kind, col, label in (('dephasing', BLUE, 'dephasing'), ('damping', ORANGE, 'amplitude damping'),
                             ('erasure', GREEN, 'erasure')):
        ax.plot(ps, [kink(*numbers(kind, p)) for p in ps], color=col, label=label)
    ax.set_xlabel('rate of the noise')
    ax.set_ylabel(r'Page point $a_*$')
    ax.set_ylim(0.45, 1.02)
    ax.legend()
    save(fig, 'points')


@figure
def coherent():
    fig, ax = new()
    ps = np.linspace(0, 0.45, 451)
    for order, col, label in ((1, BLUE, r'$h-g$'), (2, ORANGE, r'$h_2-g_2$')):
        vals = [numbers('depolarising', p, order) for p in ps]
        ax.plot(ps, [(h - g) / LN2 for h, g in vals], color=col, label=label)
    ax.axhline(0, color='black', lw=0.6)
    ax.axvspan(threshold('depolarising', 1), threshold('depolarising', 2), color='#eeeeee')
    ax.text(0.253, 0.55, 'window', ha='center')
    ax.set_xlabel(r'depolarising rate $p$')
    ax.set_ylabel('bits')
    ax.legend()
    save(fig, 'coherent')


@figure
def window():
    fig, axes = new(6.4, 2.5, 2)
    for ax, order, title in zip(axes, (1, 2), ('von Neumann', 'second Rényi')):
        h, g = numbers('depolarising', 0.25, order)
        ax.plot(A, curve(A, h, g) / LN2, color=BLUE)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r'fraction $a$')
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel('entropy per site, bits')
    save(fig, 'window')


@figure
def phase():
    fig, ax = new(5, 3)
    ps = np.linspace(0, 0.4, 400)
    for order, col, label in ((1, BLUE, 'von Neumann'), (2, ORANGE, 'second Rényi')):
        line = [kink(*numbers('depolarising', p, order)) for p in ps]
        ax.plot(ps, line, color=col, label=label)
    ax.text(0.06, 0.3, r'$S=|A|\,h$', fontsize=10)
    ax.text(0.015, 0.88, r'$S=|A^c|\ln 2+|A|\,g$', fontsize=10)
    ax.set_xlabel(r'depolarising rate $p$')
    ax.set_ylabel(r'fraction $a$ of the sites')
    ax.set_ylim(0, 1)
    ax.legend(loc='lower right')
    save(fig, 'phase')


@figure
def mixed():
    """a fraction f of the sites is noisy, the rest is clean; the region takes noisy sites first"""
    fig, ax = new()
    h, g = numbers('depolarising', 0.3)
    for f, col in zip((0.0, 0.25, 0.5, 0.75, 1.0), COLS):
        noisy = np.minimum(A, f)
        ax.plot(A, np.minimum(A * LN2, (1 - A) * LN2 + noisy * g) / LN2, color=col, label=r'$f=%g$' % f)
    ax.set_xlabel(r'fraction $a$ of the sites, noisy ones first')
    ax.set_ylabel(r'$S/(V\ln 2)$')
    ax.legend()
    save(fig, 'mixed')


@figure
def global_noise():
    fig, ax = new()
    h, g = numbers('depolarising', 0.05)
    for t, col in zip((1.0, 0.75, 0.5, 0.25, 0.0), COLS):
        ax.plot(A, ((1 - t) * A * h + t * curve(A, h, g)) / LN2, color=col, label=r'$t=%g$' % t)
    ax.set_xlabel(r'fraction $a$ of the sites')
    ax.set_ylabel(r'$S/(V\ln 2)$')
    ax.legend()
    save(fig, 'global_noise')


@figure
def qudits():
    fig, axes = new(6.4, 2.5, 2)
    for ax, order, title in zip(axes, (1, 2), ('von Neumann', 'second Rényi')):
        for d, col in zip((2, 3, 5, 11), COLS):
            top = threshold('depolarising', order, d)
            ps = np.linspace(0, top * 0.999, 200)
            ax.plot(ps, [kink(*numbers('depolarising', p, order, d), d) for p in ps], color=col, label=r'$d=%d$' % d)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r'rate $p$')
    axes[0].set_ylabel(r'Page point $a_*$')
    axes[0].legend()
    save(fig, 'qudits')


@figure
def information():
    """mutual information of two regions of a third of the sites each, and minus I3 of three quarters"""
    fig, ax = new()
    ps = np.linspace(0, 0.3, 301)
    two, three = [], []
    for p in ps:
        h, g = numbers('depolarising', p)
        S = lambda a: float(curve(a, h, g))
        two.append((2 * S(1 / 3) - S(2 / 3)) / LN2)
        three.append((3 * S(0.5) - 3 * S(0.25) - S(0.75)) / LN2)
    ax.plot(ps, two, color=BLUE, label=r'$I(A{:}B)$, thirds')
    ax.plot(ps, three, color=RED, label=r'$-I_3$, quarters')
    ax.set_xlabel(r'depolarising rate $p$')
    ax.set_ylabel('bits per site')
    ax.legend()
    save(fig, 'information')


# ---------------------------------------------------------------- finite sizes
def finite(name, kind, p, V=10):
    fig, ax = new()
    a = np.arange(V + 1) / V
    for order, col, label in ((1, BLUE, 'von Neumann'), (2, ORANGE, 'second Rényi')):
        h, g = numbers(kind, p, order)
        ax.plot(A, curve(A, h, g) / LN2, color=col, ls='--', lw=0.8)
        ax.plot(a, exact(kind, p, V)[:, order - 1] / (V * LN2), 'o-', color=col, ms=3, label=label)
    ax.set_xlabel(r'fraction $a$ of the sites')
    ax.set_ylabel(r'$S/(V\ln 2)$')
    ax.legend()
    save(fig, name)


@figure
def weak():
    finite('weak', 'depolarising', 0.05)


@figure
def strong():
    finite('strong', 'depolarising', 0.25)


@figure
def damped():
    finite('damped', 'damping', 0.2)


@figure
def sizes():
    fig, ax = new()
    h, g = numbers('depolarising', 0.05)
    ax.plot(A, curve(A, h, g) / LN2, color='black', ls='--', label='large size')
    for V, col in zip((4, 6, 8, 10), COLS):
        a = np.arange(V + 1) / V
        ax.plot(a, exact('depolarising', 0.05, V)[:, 0] / (V * LN2), 'o-', ms=3, color=col, label=r'$V=%d$' % V)
    ax.set_xlabel(r'fraction $a$ of the sites')
    ax.set_ylabel(r'$S/(V\ln 2)$')
    ax.legend()
    save(fig, 'sizes')


@figure
def gaps():
    fig, ax = new()
    Vs = (4, 5, 6, 7, 8, 9, 10)
    for p, col in ((0.05, BLUE), (0.25, ORANGE)):
        h, g = numbers('depolarising', p)
        worst = []
        for V in Vs:
            got = exact('depolarising', p, V)[1:, 0]
            want = [float(curve(v / V, h, g)) * V for v in range(1, V + 1)]
            worst.append(max(abs(x - y) for x, y in zip(got, want)) / V / LN2)
        ax.plot(Vs, worst, 'o-', color=col, ms=3, label=r'$p=%g$' % p)
    ax.set_xlabel(r'number of sites $V$')
    ax.set_ylabel('largest gap per site, bits')
    ax.set_ylim(0, None)
    ax.legend()
    save(fig, 'gaps')


@figure
def samples():
    fig, ax = new()
    V = 8
    for v, col in ((2, BLUE), (5, ORANGE), (8, GREEN)):
        vals = [exact('depolarising', 0.1, V, seed)[v, 0] / LN2 for seed in range(40)]
        ax.hist(vals, bins=np.linspace(min(vals) - 0.01, max(vals) + 0.01, 14), color=col, label=r'%d sites' % v)
    ax.set_xlabel('von Neumann entropy, bits')
    ax.set_ylabel('random states')
    ax.legend()
    save(fig, 'samples')


@figure
def purity():
    fig, ax = new()
    for V, col in zip((4, 8, 16, 64), COLS):
        a = np.arange(V + 1) / V
        ax.plot(a, [purity_formula(v, V, 'depolarising', 0.1) / (V * LN2) for v in range(V + 1)], color=col,
                label=r'$V=%d$' % V)
    h, g = numbers('depolarising', 0.1, 2)
    ax.plot(A, curve(A, h, g) / LN2, color='black', ls='--', label='large size')
    ax.set_xlabel(r'fraction $a$ of the sites')
    ax.set_ylabel(r'$S_2/(V\ln 2)$')
    ax.legend()
    save(fig, 'purity')


@figure
def purity_check():
    fig, ax = new()
    V = 8
    vs = np.arange(V + 1)
    for p, col in ((0.05, BLUE), (0.15, ORANGE), (0.3, GREEN)):
        ax.plot(vs, [purity_formula(v, V, 'depolarising', p) / LN2 for v in vs], color=col, label=r'$p=%g$' % p)
        mean = np.mean([np.exp(-exact('depolarising', p, V, seed)[:, 1]) for seed in range(20)], axis=0)
        ax.plot(vs, -np.log(mean) / LN2, 'o', color=col, ms=3.5)
    ax.set_xlabel(r'number of sites in the region, $V=8$')
    ax.set_ylabel(r'$S_2$, bits')
    ax.legend()
    save(fig, 'purity_check')


def gate(rng):
    z = (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) / sqrt(2)
    q, r = np.linalg.qr(z)
    return (q * (np.diag(r) / np.abs(np.diag(r)))).reshape(2, 2, 2, 2)


def circuit_purities(V, depth, kraus, rng):
    """average purities after a brickwork circuit on a ring followed by the noise"""
    psi = np.zeros([2] * V, dtype=complex)
    psi[(0,) * V] = 1
    for layer in range(depth):
        for i in range(layer % 2, V, 2):
            j = (i + 1) % V
            psi = np.moveaxis(np.tensordot(gate(rng), psi, axes=((2, 3), (i, j))), (0, 1), (i, j))
    vec = psi.reshape(-1)
    rho = np.outer(vec, vec.conj()).reshape([2] * (2 * V))
    for site in range(V):
        new_rho = 0
        for k in kraus:
            y = np.moveaxis(np.tensordot(k, rho, axes=(1, site)), 0, site)
            new_rho = new_rho + np.moveaxis(np.tensordot(k.conj(), y, axes=(1, V + site)), 0, V + site)
        rho = new_rho
    rho = rho.reshape(2**V, 2**V)
    return np.array([1.0] + [float(np.sum(np.abs(N.reduced(rho, v, V))**2)) for v in range(1, V + 1)])


@figure
def circuits():
    fig, ax = new()
    V, p = 8, 0.05
    vs = np.arange(V + 1)
    rng = np.random.default_rng(5)
    for depth, col in zip((1, 2, 4, 8), COLS):
        mean = np.mean([circuit_purities(V, depth, N.depolarising(p), rng) for _ in range(30)], axis=0)
        ax.plot(vs, -np.log(mean) / LN2, 'o-', ms=3, color=col, label='depth %d' % depth)
    ax.plot(vs, [purity_formula(v, V, 'depolarising', p) / LN2 for v in vs], color='black', ls='--',
            label='random state')
    ax.set_xlabel(r'number of sites in the region, $V=8$')
    ax.set_ylabel(r'$S_2$ from the average purity, bits')
    ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5))
    save(fig, 'circuits')


@figure
def measure():
    """how many random states are needed to see that the purity curve turns over"""
    fig, ax = new()
    V = 8
    for p, col in ((0.05, BLUE), (0.15, ORANGE), (0.25, GREEN)):
        data = np.array([np.exp(-exact('depolarising', p, V, seed)[:, 1]) for seed in range(40)])
        spread = data.std(axis=0) / data.mean(axis=0) / LN2
        ax.semilogy(np.arange(1, V + 1), spread[1:], 'o-', ms=3, color=col, label=r'$p=%g$' % p)
    ax.set_xlabel(r'number of sites in the region, $V=8$')
    ax.set_ylabel(r'spread of $S_2$ between states, bits')
    ax.legend()
    save(fig, 'measure')


@figure
def charge():
    """fixed number of ones: the thermal state of one site takes the place of 1/2"""
    import charge_check as Q
    fig, ax = new(5.6, 3)
    vs = np.linspace(0, Q.V, 401)
    for n, col in ((5, BLUE), (3, ORANGE), (1, GREEN)):
        h, g, u = Q.numbers(n)
        ax.plot(vs / Q.V, np.minimum(vs * h, (Q.V - vs) * u + vs * g) / LN2, '--', color=col)
        ax.plot(np.arange(1, Q.V + 1) / Q.V, Q.curve(n) / LN2, 'o', ms=3.5, color=col, label=r'$n=%d$' % n)
    ax.set_xlabel(r'fraction $a$ of collected qubits')
    ax.set_ylabel(r'$S(B_A)$, bits')
    ax.legend()
    save(fig, 'charge')


if __name__ == '__main__':
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        FIGS[n]()
        print(n, flush=True)
    print(len(FIGS), 'figures defined')
    print('thresholds: depolarising vN %.4f Renyi-2 %.4f (%.4f); damping %.4f %.4f; erasure %.4f %.4f'
          % (threshold('depolarising', 1), threshold('depolarising', 2), (3 - sqrt(3)) / 4,
             threshold('damping', 1), threshold('damping', 2), threshold('erasure', 1), threshold('erasure', 2)))
