"""Numerics for the switchback theorems.
  rank     : numerical rank of the Jacobian of g -> U^dag Z_1 U (and g -> U), Haar gates, small n
  rank_paper : the same, for the sequence of small cases whose values are quoted in the paper
  clifford : distinct Pauli tangent directions at random Clifford points, large n
  epidemic : number of gates in the light cone against the limit law Phi(s-G)
  pot      : the potential function used in the collision lemma (checked exhaustively)
Gates are listed in the order of increasing distance from W.
"""
import sys, json, math, random, itertools
import numpy as np

# ---------------------------------------------------------------- exact rank
I2 = np.eye(2)
PX = np.array([[0, 1], [1, 0]], complex)
PY = np.array([[0, -1j], [1j, 0]])
PZ = np.diag([1, -1]).astype(complex)
P1 = [I2.astype(complex), PX, PY, PZ]


def haar(d, rng):
    z = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / math.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def apply_right(M, G, a, b, n):
    """return M * (G on qubits a,b)"""
    d = 2 ** n
    T = M.reshape([d] + [2] * n)
    g = G.reshape(2, 2, 2, 2)
    T = np.tensordot(T, g, axes=([1 + a, 1 + b], [0, 1]))
    T = np.moveaxis(T, [-2, -1], [1 + a, 1 + b])
    return T.reshape(d, d)


def numrank(rows):
    if not rows:
        return 0
    A = np.array(rows)
    s = np.linalg.svd(A, compute_uv=False)
    return int((s > 1e-9 * s[0]).sum())


def rank_once(n, T, rng):
    d = 2 ** n
    pairs = []
    for _ in range(T):
        a, b = rng.choice(n, 2, replace=False)
        pairs.append((int(a), int(b)))
    I = {0}
    red = []
    for (a, b) in pairs:
        if a in I or b in I:
            I |= {a, b}
            red.append((a, b))
    M = len(red)
    W = np.diag(np.where((np.arange(d) >> (n - 1)) & 1, -1.0, 1.0)).astype(complex)

    def tangents(gates, precursor):
        V = np.eye(d, dtype=complex)
        rows = []
        for (a, b) in gates:
            Vd = V.conj().T
            for i, j in itertools.product(range(4), repeat=2):
                if i == 0 and j == 0:
                    continue
                s = np.kron(P1[i], P1[j])
                Q = apply_right(V, s, a, b, n) @ Vd
                if precursor:
                    Q = 1j * (W @ Q - Q @ W)
                rows.append(np.concatenate([Q.real.ravel(), Q.imag.ravel()]))
            V = apply_right(V, haar(4, rng), a, b, n)
        return rows

    return dict(n=n, T=T, M=M, I=len(I),
                rank_precursor=numrank(tangents(red, True)),
                rank_forward=numrank(tangents(pairs, False)))


# ---------------------------------------------------------------- Clifford points
def symp_group():
    """all 4x4 symplectic maps on 2 qubits, as tables on 4-bit labels (xa,za,xb,zb)"""
    def form(u, v):
        return (((u & 1) & (v >> 1 & 1)) ^ ((u >> 1 & 1) & (v & 1)) ^
                ((u >> 2 & 1) & (v >> 3 & 1)) ^ ((u >> 3 & 1) & (v >> 2 & 1)))
    basis = [1, 2, 4, 8]
    out = []
    for img in itertools.product(range(1, 16), repeat=4):
        if all(form(img[i], img[j]) == form(basis[i], basis[j]) for i in range(4) for j in range(i + 1, 4)):
            tab = [0] * 16
            for v in range(16):
                r = 0
                for i in range(4):
                    if v >> i & 1:
                        r ^= img[i]
                tab[v] = r
            out.append(tab)
    return out, form


W2 = [v for v in range(16) if (v & 3) and (v >> 2)]


def clifford_once(n, T, rng, G, form, precursor):
    inv = []
    for t in G:
        ti = [0] * 16
        for v in range(16):
            ti[t[v]] = v
        inv.append(ti)
    good = [[k for k in range(len(G)) if inv[k][A] in W2] for A in range(16)]
    # tableau of V_k: images of X_q, Z_q, each a Pauli encoded as one integer (2 bits per qubit)
    img = [[1 << (2 * q), 1 << (2 * q + 1)] for q in range(n)]
    P = {0: 2}              # precursor V_k^dag W V_k, sparse: qubit -> (x,z) bits ; start Z_1
    I = {0}
    seen = set()
    total = 0
    M = 0
    for _ in range(T):
        a, b = rng.sample(range(n), 2)
        if precursor:
            if a not in I and b not in I:
                continue
            I.add(a); I.add(b)
            A = P.get(a, 0) | (P.get(b, 0) << 2)
            fam = [s for s in W2 if form(s, A)]
            k = rng.choice(good[A])
        else:
            fam = W2
            k = rng.randrange(len(G))
        M += 1
        cols = [img[a][0], img[a][1], img[b][0], img[b][1]]

        def comb(v):
            r = 0
            for i in range(4):
                if v >> i & 1:
                    r ^= cols[i]
            return r
        for s in fam:
            seen.add(comb(s))
            total += 1
        S = G[k]
        new = [comb(S[1]), comb(S[2]), comb(S[4]), comb(S[8])]
        img[a] = [new[0], new[1]]
        img[b] = [new[2], new[3]]
        if precursor:
            B = inv[k][A]
            P[a] = B & 3
            P[b] = B >> 2
    return M, total, len(seen)


def multi_once(n, T, k, rng, G, inv, form):
    """k independent circuits, uniform Clifford gates; distinct far-end images of the anticommuting directions"""
    seen = set()
    total = 0
    touched = 0
    for _ in range(k):
        P = {0: 2}
        word = []
        for t in range(T):
            a, b = rng.sample(range(n), 2)
            c = rng.randrange(len(G))
            A = P.get(a, 0) | (P.get(b, 0) << 2)
            fam = [s for s in W2 if form(s, A)] if A else []
            word.append((a, b, c, fam))
            if A:
                touched += 1
                B = inv[c][A]
                for q, v in ((a, B & 3), (b, B >> 2)):
                    if v:
                        P[q] = v
                    else:
                        P.pop(q, None)
        img = [[1 << (2 * q), 1 << (2 * q + 1)] for q in range(n)]
        for a, b, c, fam in reversed(word):
            cols = [img[a][0], img[a][1], img[b][0], img[b][1]]

            def comb(v):
                r = 0
                for i in range(4):
                    if v >> i & 1:
                        r ^= cols[i]
                return r
            S = inv[c]
            for s in fam:
                seen.add(comb(S[s]))
                total += 1
            new = [comb(S[1]), comb(S[2]), comb(S[4]), comb(S[8])]
            img[a] = [new[0], new[1]]
            img[b] = [new[2], new[3]]
    return total, len(seen), touched


def merges(n, T, rng):
    """gates that can be absorbed into the previous gate on the same pair"""
    last = [None] * n
    m = 0
    for _ in range(T):
        a, b = rng.sample(range(n), 2)
        if last[a] is not None and last[a] == last[b]:
            m += 1
        else:
            last[a] = last[b] = object()
    return m


# ---------------------------------------------------------------- epidemic
def Phi(x):
    x = np.asarray(x, float)
    lg = 1 / (1 + np.exp(-x))
    return 0.5 * (np.logaddexp(0, x) + lg)


def epidemic(n, trials, s_list, rng):
    N2 = n * (n - 1) / 2
    m = np.arange(1, n, dtype=float)
    q = m * (n - m) / N2
    p = 1 - (n - m) * (n - m - 1) / (n * (n - 1))
    Ts = [int(round(n / 2 * (math.log(n) + s))) for s in s_list]
    Ms = np.zeros((trials, len(s_list)))
    Is = np.zeros((trials, len(s_list)))
    G = np.zeros(trials)
    half = n // 2
    for tr in range(trials):
        gap = rng.geometric(q).astype(float)
        other = rng.binomial((gap - 1).astype(np.int64), np.clip((p - q) / (1 - q), 0, 1))
        time = np.cumsum(gap)
        inf = np.cumsum(other + 1.0)
        start = np.concatenate([[0.0], time])            # time at which |I|=m begins, m=1..n
        base = np.concatenate([[0.0], inf])
        rate = np.concatenate([p, [1.0]])
        G[tr] = start[half - 1] * 2 / n - math.log(n)    # logit(1/2)=0
        for j, T in enumerate(Ts):
            idx = np.searchsorted(start, T, side="right") - 1
            Is[tr, j] = idx + 1
            # infected gates inside the current interval, linear interpolation
            if idx < n - 1:
                frac = (T - start[idx]) / gap[idx]
                Ms[tr, j] = base[idx] + frac * other[idx]
            else:
                Ms[tr, j] = base[idx] + (T - start[idx])
    return Ts, Ms, Is, G


def pot(n):
    """f(w)=sum_{u>=w} d_u ; check the drift inequality with worst-case up/down probabilities"""
    d = [0.0] * (n + 1)
    d[2] = (2 * n - 3) / (n - 2)
    for u in range(3, n):
        d[u] = d[u - 1] * (u - 1) / (2 * (n - u))
    f = [sum(d[w:n]) for w in range(n + 1)]
    f[0] = f[1]
    eps = (2 * n - 3) / 2 ** (n - 2)
    worst = -1e9
    for w in range(1, n + 1):
        up = (n - w) / (2 * n - w - 1)
        dn = (w - 1) / (2 * (2 * n - w - 1))
        drift = (up * (f[w + 1] - f[w]) if w < n else 0) + (dn * (f[w - 1] - f[w]) if w > 1 else 0)
        worst = max(worst, drift + (1.0 if w == 2 else 0.0) - eps)
    return f[1], worst


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "pot":
        for n in (12, 16, 30, 100, 1000):
            print("pot", n, "f(1)=%.4f max violation=%.2e" % pot(n))
    if what == "rank":
        rng = np.random.default_rng(1)
        for n, Ts in ((4, (3, 6, 10, 16, 24, 40)), (5, (4, 8, 14, 22, 32, 60)), (6, (5, 10, 18, 30, 45, 70))):
            for T in Ts:
                for rep in range(3):
                    print("rank", json.dumps(rank_once(n, T, rng)), flush=True)
    if what == "rank_paper":
        rng = np.random.default_rng(1)
        for n, T in ((3, 6), (3, 12), (4, 6), (4, 16), (4, 40), (5, 14), (5, 60), (6, 30)):
            print("rank", json.dumps(rank_once(n, T, rng)), flush=True)
    if what == "clifford":
        rng = random.Random(2)
        G, form = symp_group()
        print("group order", len(G))
        for n in (16, 32, 64, 128, 256, 512, 1024, 2048):
            for c in (1, 3, 8, 20):
                T = c * n
                for precursor in (True, False):
                    tot = dis = Ms = lb = 0
                    reps = max(4, 4096 // n)
                    for _ in range(reps):
                        M, t, s = clifford_once(n, T, rng, G, form, precursor)
                        tot += t; dis += s; Ms += M
                        lb += s / max(M, 1)
                    print("cliff", json.dumps(dict(n=n, T=T, precursor=precursor, M=Ms / reps,
                          missing_frac=1 - dis / max(tot, 1), bound_delta=pot(n)[0] / (2 * n - 3) + T * 2.0 ** (2 - n),
                          distinct_per_gate=lb / reps)), flush=True)
    if what == "multi":
        rng = random.Random(4)
        G, form = symp_group()
        inv = []
        for t in G:
            ti = [0] * 16
            for v in range(16):
                ti[t[v]] = v
            inv.append(ti)
        for n in (32, 128, 512, 2048):
            for c in (10, 30):
                for k in (1, 2, 4):
                    T = c * n
                    tot = dis = tch = 0
                    reps = max(2, 512 // n)
                    for _ in range(reps):
                        t, d, h = multi_once(n, T, k, rng, G, inv, form)
                        tot += t; dis += d; tch += h
                    print("multi", json.dumps(dict(n=n, T=T, k=k, N_per_gate=tot / (reps * k * T),
                          touched_frac=tch / (reps * k * T), missing_frac=1 - dis / max(tot, 1),
                          merge_frac=merges(n, 200000, rng) / 200000, one_over=1 / (2 * n - 3))), flush=True)
    if what == "epidemic":
        rng = np.random.default_rng(3)
        s_list = [-3, -1, 0, 1, 3, 6]
        for n, trials in ((1000, 4000), (10000, 4000), (100000, 1000)):
            Ts, Ms, Is, G = epidemic(n, trials, s_list, rng)
            qs = np.quantile(G, [0.1, 0.25, 0.5, 0.75, 0.9])
            gq = [-math.log(-math.log(u)) for u in (0.1, 0.25, 0.5, 0.75, 0.9)]
            print("epi", n, "G quantiles", np.round(qs, 3).tolist(), "gumbel", np.round(gq, 3).tolist(),
                  "mean", round(float(G.mean()), 3), "var", round(float(G.var()), 3), "pi^2/6=1.645")
            # law of M/n against Phi(s-G') with G' standard Gumbel
            g = rng.gumbel(size=200000)
            for j, s in enumerate(s_list):
                a = np.quantile(Ms[:, j] / n, [0.1, 0.5, 0.9])
                b = np.quantile(Phi(s - g), [0.1, 0.5, 0.9])
                print("epi", n, "s=%g" % s, "M/n q10,50,90", np.round(a, 4).tolist(), "limit", np.round(b, 4).tolist())
            np.savez("epidemic_%d.npz" % n, s=np.array(s_list), M=Ms, I=Is, G=G)
