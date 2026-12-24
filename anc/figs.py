"""Figures 'circuit', 'bounds' and 'epidemic' of the paper.

    python figs.py          (a few seconds; writes the pdf files one folder up)

Prints the largest difference between the simulated and the limiting quantiles of
M_T/n (n = 10000, 2000 samples) and the quantiles of the delay.
"""
import math, os, random, sys
sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from switchback_num import epidemic, Phi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "pdf.fonttype": 42})
BLUE, RED = "#1f4e9a", "#b22222"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def cone(pairs, n):
    I, kept = {0}, []
    for a, b in pairs:
        if a in I or b in I:
            I |= {a, b}
            kept.append(True)
        else:
            kept.append(False)
    return kept, I


# ---- the circuit of a precursor, kept and cancelled gates
n, T = 8, 12
for seed in range(1000):
    r = random.Random(seed)
    pairs = [tuple(sorted(r.sample(range(n), 2))) for _ in range(T)]
    kept, I = cone(pairs, n)
    if sum(kept) == 7 and len(I) == 7 and kept[0]:
        break
print("circuit figure: seed", seed, "kept", [t + 1 for t, k in enumerate(kept) if k], "cone size", len(I))
fig, ax = plt.subplots(figsize=(6.4, 2.6))
for q in range(n):
    ax.plot([-T - 1, T + 1], [-q, -q], color="black", lw=0.6, zorder=0)
    ax.text(-T - 1.3, -q, str(q + 1), ha="right", va="center")
for side in (-1, 1):
    for t, (a, b) in enumerate(pairs, start=1):
        x = side * t
        style = dict(color="black", lw=1.6) if kept[t - 1] else dict(color="black", lw=0.8, ls=(0, (2, 2)))
        ax.plot([x, x], [-a, -b], zorder=1, **style)
        for q in (a, b):
            ax.plot([x], [-q], marker="o", ms=5, mec="black",
                    mfc="black" if kept[t - 1] else "white", zorder=2)
ax.add_patch(Rectangle((-0.34, -0.36), 0.68, 0.72, fc="white", ec="black", zorder=3))
ax.text(0, 0, r"$W$", ha="center", va="center", zorder=4)
for t in range(1, T + 1):
    ax.text(-t, -n + 0.15, r"$h_{%d}$" % t, ha="center", va="top", fontsize=7)
    ax.text(t, -n + 0.15, r"$h_{%d}^{\dagger}$" % t, ha="center", va="top", fontsize=7)
ax.set_xlim(-T - 2, T + 1.2)
ax.set_ylim(-n - 0.5, 0.6)
ax.axis("off")
save(fig, "fig_circuit")

# ---- one sample of the bounds over many scrambling times
n = 1000
r = random.Random(1)
I, M = {0}, 0
L = n * math.log(n)
Tmax = int(4 * L)
ts, Ms, Is = [], [], []
for t in range(1, Tmax + 1):
    a, b = r.sample(range(n), 2)
    if a in I or b in I:
        I.add(a); I.add(b); M += 1
    if t % 50 == 0:
        ts.append(t); Ms.append(M); Is.append(len(I))
ts, Ms, Is = map(np.array, (ts, Ms, Is))
fig, ax = plt.subplots(figsize=(5.4, 3.6))
ax.plot(ts / L, (2 * Ms - 1) / L, color=RED, lw=1.6, label=r"upper bound $2M_T-1$")
ax.plot(ts / L, 2 * ts / L, color="black", lw=0.8, ls=":", label=r"circuit length $2T$")
ax.plot(ts / L, (ts - n / 3) / L, color=BLUE, lw=1.2, ls="-.", label=r"$T-n/3$ (Theorem 1.2, leading term)")
ax.plot(ts / L, np.maximum(4 * Ms - 3 * n, 0) / 9 / L, color=BLUE, lw=1.6, ls="--", label=r"$(4M_T-3n)/9$")
ax.plot(ts / L, np.maximum(2 * Is - 4, 0) / L, color=BLUE, lw=1.6, label=r"gossip bound $2|I_T|-4$")
ax.set_xlabel(r"$T/(n\log n)$")
ax.set_ylabel(r"gates $/\,(n\log n)$")
ax.set_xlim(0, 4)
ax.set_ylim(0, 8)
ax.legend(frameon=False)
save(fig, "fig_bounds")
print("bounds figure: n=%d T=%d final M=%d T-M=%d (n/2)(log n)=%.0f" % (n, Tmax, M, Tmax - M, n / 2 * math.log(n)))

# ---- the light cone and its random delay
rng = np.random.default_rng(3)
s = np.linspace(-4, 8, 25)
n, trials = 10000, 2000
Ts_, Ms_, Is_, G = epidemic(n, trials, list(s), rng)
g = rng.gumbel(size=100000)
emp = np.quantile(Ms_ / n, [0.1, 0.5, 0.9], axis=0)
lim = np.array([np.quantile(Phi(v - g), [0.1, 0.5, 0.9]) for v in s]).T
print("epidemic: max |quantile difference| of M/n = %.4f" % np.abs(emp - lim).max())
m = np.arange(1, n, dtype=float)
success = 2 * m / (n + m - 1)
C = np.array([(rng.geometric(success) - 1).sum() for _ in range(trials)])
D = 2 * C / n - math.log(n) + 1
print("delay: quantiles", np.round(np.quantile(D, [0.1, 0.5, 0.9]), 3).tolist(),
      "mean %.3f var %.3f" % (D.mean(), D.var()))
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.8))
ax[0].fill_between(s, emp[0], emp[2], color=BLUE, alpha=0.2, label="10%-90%, simulation")
ax[0].plot(s, emp[1], "k.", label="median, simulation")
ax[0].plot(s, lim[1], color=RED, label=r"quantiles of $\Phi(s-G)$")
ax[0].plot(s, lim[0], color=RED, ls="--")
ax[0].plot(s, lim[2], color=RED, ls="--")
ax[0].set_xlabel(r"$s$")
ax[0].set_ylabel(r"$M_T/n$")
ax[0].legend(frameon=False, fontsize=7)
y = np.linspace(-3, 7, 200)
ax[1].hist(D, bins=40, density=True, color=BLUE, alpha=0.35, label="simulation")
ax[1].plot(y, np.exp(-y - np.exp(-y)), color=RED, label="Gumbel density")
ax[1].set_xlabel(r"$\frac{2}{n}(T-M_T)-\log n+1$")
ax[1].legend(frameon=False, fontsize=7)
save(fig, "fig_epidemic")
