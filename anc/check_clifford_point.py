"""Exact-point check of the tangent formula.

Builds circuits of two-qubit Clifford matrices, computes the numerical rank of the
Jacobian there and compares it with the number of distinct Pauli directions (up to
sign).  Seven sizes, two samples each, circuit and precursor: 28 cases for
n = 3, 4, 5.  Every line should end with OK.

    python check_clifford_point.py
"""
import itertools, random, sys
sys.dont_write_bytecode = True
import numpy as np
from switchback_num import apply_right, numrank, P1

H = np.array([[1, 1], [1, -1]]) / 2 ** 0.5
S = np.diag([1, 1j])
CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], complex)
SW = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], complex)
GENS = [np.kron(H, np.eye(2)), np.kron(np.eye(2), H), np.kron(S, np.eye(2)), np.kron(np.eye(2), S), CX, SW @ CX @ SW]


def cliff(r):
    g = np.eye(4, dtype=complex)
    for _ in range(40):
        g = g @ GENS[r.randrange(6)]
    return g


def key(Q):
    f = Q.ravel()
    k = np.flatnonzero(np.abs(f) > 1e-6)[0]
    return tuple(np.round(f / f[k] * 1, 6).tolist())


r = random.Random(5)
cases = agree = 0
for n, T in ((3, 5), (3, 12), (4, 8), (4, 20), (4, 40), (5, 12), (5, 30)):
    for rep in range(2):
        d = 2 ** n
        W = np.diag(np.where((np.arange(d) >> (n - 1)) & 1, -1.0, 1.0)).astype(complex)
        for precursor in (False, True):
            V = np.eye(d, dtype=complex)
            I = {0}
            rows, seen, total, M = [], set(), 0, 0
            for _ in range(T):
                a, b = r.sample(range(n), 2)
                if precursor:
                    if a not in I and b not in I:
                        continue
                    I |= {a, b}
                M += 1
                Vd = V.conj().T
                for i, j in itertools.product(range(4), repeat=2):
                    if not (i and j):
                        continue
                    Q = apply_right(V, np.kron(P1[i], P1[j]), a, b, n) @ Vd
                    X = 1j * (W @ Q - Q @ W) if precursor else Q
                    rows.append(np.concatenate([X.real.ravel(), X.imag.ravel()]))
                    if not precursor or np.abs(W @ Q + Q @ W).max() < 1e-8:
                        seen.add(key(Q))
                        total += 1
                V = apply_right(V, cliff(r), a, b, n)
            rank = numrank(rows)
            cases += 1
            agree += rank == len(seen)
            print(n, T, "precursor" if precursor else "forward ", "M", M, "directions", total,
                  "distinct", len(seen), "rank", rank, "OK" if rank == len(seen) else "DIFF")
print("%d of %d cases agree" % (agree, cases))
