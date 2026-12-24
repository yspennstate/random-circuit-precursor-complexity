"""Exhaustive test: fewest calls when N members must all learn everything and h relays
are all joined to the members by chains of calls.  Expected: Gamma(N) + h."""
import itertools


def gamma(N):
    return {2: 1, 3: 3}.get(N, 2 * N - 4)


def minimum(N, h):
    n = N + h
    full = (1 << N) - 1
    know = tuple([1 << i for i in range(N)] + [0] * h)
    comp = tuple(range(n))                       # component label of each vertex
    level, seen, d = {(know, comp)}, {(know, comp)}, 0
    pairs = list(itertools.combinations(range(n), 2))
    while True:
        for k, c in level:
            if all(k[i] == full for i in range(N)) and all(c[N + j] == c[0] for j in range(h)):
                return d
        new = set()
        for k, c in level:
            for a, b in pairs:
                u = k[a] | k[b]
                kk = list(k)
                kk[a] = kk[b] = u
                lo, hi = sorted((c[a], c[b]))
                s = (tuple(kk), tuple(lo if x == hi else x for x in c))
                if s not in seen:
                    seen.add(s)
                    new.add(s)
        level, d = new, d + 1


bad = 0
for N, h in [(2, 1), (2, 2), (2, 3), (3, 1), (3, 2), (3, 3), (4, 1), (4, 2), (5, 1)]:
    got, want = minimum(N, h), gamma(N) + h
    bad += got != want
    print("N=%d relays=%d minimum %d expected %d" % (N, h, got, want), flush=True)
print("mismatches:", bad)
