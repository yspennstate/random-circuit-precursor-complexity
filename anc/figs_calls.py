"""Figures 'calls', 'relay' and 'gossip window' of the paper.

    python figs_calls.py    (under a minute; writes the pdf files one folder up)

Prints the counts d_e of the two small words, the largest deviation of |I_T|/n and
M_T/n from their limits for three sequences with n = 2^16, and the ratio of the
upper bound to the gossip bound at x = 0 and x = -3.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "axes.linewidth": 0.7, "pdf.fonttype": 42})
BLUE, GREEN, RED, GREY = "#1f5aa6", "#2b8a4b", "#b23b3b", "#999999"


def say(*a):
    print(*a, flush=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, name), metadata={"CreationDate": None})
    plt.close(fig)


def comparable(n, times, a, b, tm, v):
    """the events comparable with the marker (tm, v)"""
    comp = np.zeros(len(times), dtype=bool)
    k0 = int(np.searchsorted(times, tm))
    for idx in (range(k0, len(times)), range(k0 - 1, -1, -1)):
        mark = bytearray(n)
        mark[v] = 1
        for i in idx:
            x, y = a[i], b[i]
            if mark[x] or mark[y]:
                comp[i] = True
                mark[x] = mark[y] = 1
    return comp


def counts(times, cuts, comps):
    last = times < cuts[0]
    d = np.zeros(len(times), dtype=np.int16)
    for j, c in enumerate(comps):
        bit = times < cuts[j + 1]
        d += c & (bit != last)
        last = np.where(c, bit, last)
    d += (times < cuts[-1]) != last
    return d


# ---------------------------------------------------------------- precursor bounds in the window
def cone_run(n, seed):
    rng = np.random.default_rng(seed)
    L = np.log(n)
    Tmax = int(n / 2 * (L + 6))
    a = rng.integers(0, n, Tmax)
    b = (a + 1 + rng.integers(0, n - 1, Tmax)) % n
    a, b = a.tolist(), b.tolist()
    mark = bytearray(n)
    mark[0] = 1
    I, M = 1, 0
    Is, Ms = np.zeros(Tmax + 1, np.int64), np.zeros(Tmax + 1, np.int64)
    Is[0] = 1
    logW = None
    for t in range(Tmax):
        x, y = a[t], b[t]
        if mark[x] or mark[y]:
            M += 1
            I += (not mark[x]) + (not mark[y])
            mark[x] = mark[y] = 1
            if logW is None and I >= int(n ** 0.5):
                logW = np.log(I) - 2 * (t + 1) / n
        Is[t + 1], Ms[t + 1] = I, M
    return Is, Ms, logW


def fig_window():
    n = 2 ** 16
    L = np.log(n)
    x = np.linspace(-6, 4, 500)
    z = np.exp(x)
    iota = z / (1 + z)
    Phi = (iota + np.log1p(z)) / 2
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.2, 2.8))
    ax.plot(x, 2 * Phi, color=BLUE, lw=1.5, label=r"upper: $2\Phi$")
    ax.plot(x, 2 * iota, color=RED, lw=1.5, label=r"lower: $2\iota$")
    ax.plot(x, np.maximum((4 * Phi - 3) / 9, 0), color=GREEN, lw=1.0, ls="-.", label=r"$(4\Phi-3)/9$")
    worst = 0
    for seed, mk in ((1, "o"), (2, "s"), (3, "^")):
        Is, Ms, logW = cone_run(n, seed)
        for xx in np.arange(-4.5, 3.6, 1.0):
            T = int(round(n / 2 * (L + xx - logW)))
            if T < len(Is):
                ax.plot(xx, (2 * Ms[T] - 1) / n, mk, color=BLUE, ms=3, mfc="none")
                ax.plot(xx, (2 * Is[T] - 4) / n, mk, color=RED, ms=3, mfc="none")
                zz = np.exp(xx)
                worst = max(worst, abs(Is[T] / n - zz / (1 + zz)),
                            abs(Ms[T] / n - (zz / (1 + zz) + np.log1p(zz)) / 2))
        say("window seed %d: log W = %.3f" % (seed, logW))
    say("window: n=2^16, largest deviation of |I|/n, M/n from the limits: %.3f" % worst)
    ax.set_xlabel(r"$x=s-G$")
    ax.set_ylabel(r"two-qubit gates $/\,n$")
    ax.set_ylim(0, 6)
    ax.legend(frameon=False, fontsize=7.5)
    bx.plot(x, Phi / iota, color=BLUE, lw=1.5, label="upper / gossip bound")
    dimb = (4 * Phi - 3) / 9
    bx.plot(x, np.where(dimb > 0, 2 * Phi / np.where(dimb > 0, dimb, 1), np.nan), color=GREY, lw=1.1, ls="--",
            label="upper / dimension bound")
    bx.axhline(1, color="black", lw=0.5)
    bx.set_xlabel(r"$x=s-G$")
    bx.set_ylabel("ratio of the two sides")
    bx.set_ylim(0, 10)
    bx.legend(frameon=False, fontsize=7.5)
    save(fig, "fig_gossip_window.pdf")
    say("ratio upper/gossip at x=0: %.4f, at x=-3: %.4f" % (
        ((0.5 + np.log(2)) / 2) / 0.5,
        (lambda q: ((q / (1 + q) + np.log1p(q)) / 2) / (q / (1 + q)))(np.exp(-3))))


# ---------------------------------------------------------------- a small word with its counts
def fig_schematic():
    n = 7
    gates = [(1, 2), (4, 5), (0, 1), (5, 6), (2, 3), (3, 4), (1, 5), (0, 6), (2, 4), (0, 1), (3, 6), (4, 5)]
    times = np.arange(1, len(gates) + 1, dtype=float)
    a, b = [g[0] for g in gates], [g[1] for g in gates]
    T = len(gates) + 1.0

    words = [([0.0, T, 0.0], [(T, 0)], r"word $(0,T,0)$, marker at $T$"),
             ([0.0, T, 0.0, T], [(T, 0), (0.0, 6)], r"word $(0,T,0,T)$, markers at $T$ and $0$")]
    cols = {0: GREY, 1: GREEN, 2: BLUE, 3: RED}
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6), sharey=True)
    for ax, (cuts, marks, title) in zip(axes, words):
        d = counts(times, cuts, [comparable(n, times, a, b, tm, v) for tm, v in marks])
        for w in range(n):
            ax.plot([0, T], [w, w], color="black", lw=0.5)
        for t, (x, y), k in zip(times, gates, d):
            col = cols[int(k)]
            ax.plot([t, t], [x, y], color=col, lw=2.0 if k else 1.0)
            ax.plot([t, t], [x, y], "o", color=col, ms=3.5)
            ax.text(t, -0.75, str(int(k)), ha="center", va="center", color="black", fontsize=8)
        for tm, v in marks:
            ax.plot(tm, v, "s", color="black", ms=6)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlim(-0.4, T + 0.4)
        ax.set_ylim(n - 0.5, -1.3)
        ax.set_xticks([0, T], ["$0$", "$T$"])
        ax.set_yticks(range(n), [str(i + 1) for i in range(n)])
        say("schematic", cuts, "d_e =", d.tolist(), "Q =", int(d.sum()))
    axes[0].set_ylabel("qubit")
    save(fig, "fig_calls.pdf")


# ---------------------------------------------------------------- removing a relay
def fig_relay():
    names = [r"$y_1$", r"$x$", r"$y_2$", r"$y_3$"]
    before = [(1, 0, 1), (2, 1, 2), (3, 1, 3), (4, 1, 0)]
    after = [(2, 0, 2), (3, 2, 3), (4, 3, 0)]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 1.9), sharey=True)
    for ax, calls, title in zip(axes, (before, after), (r"calls of the relay $x$", r"after removing $x$")):
        for w in range(4):
            if title.startswith("after") and w == 1:
                ax.plot([0, 5], [w, w], color=GREY, lw=0.5, ls=":")
            else:
                ax.plot([0, 5], [w, w], color="black", lw=0.6)
        for t, i, j in calls:
            col = RED if 1 in (i, j) else BLUE
            ax.plot([t, t], [i, j], color=col, lw=1.6)
            ax.plot([t, t], [i, j], "o", color=col, ms=4)
            ax.text(t, -0.55, r"$i_%d$" % t, ha="center", fontsize=8)
        ax.set_title(title, fontsize=8.5)
        ax.set_ylim(3.4, -0.9)
        ax.set_xticks([])
        ax.set_yticks(range(4), names)
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
    save(fig, "fig_relay.pdf")


if __name__ == "__main__":
    fig_schematic()
    fig_relay()
    fig_window()
