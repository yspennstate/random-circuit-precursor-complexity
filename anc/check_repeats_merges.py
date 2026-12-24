"""Repeated tangent directions at random Clifford points, and merged gates.

    python check_repeats_merges.py       (about a minute)

First loop: fraction of repeated directions for circuits with T = 8n gates,
n = 16, ..., 256, next to the bound delta_n.  Second loop: fraction of gates that
can be absorbed into the previous gate on the same pair, in sequences of 200000
random pairs (a property of the sequence of pairs alone), for n = 16, 64, 256.
The two loops share one random generator, so run them together to get the same
numbers.
"""
import random, sys
sys.dont_write_bytecode = True
from switchback_num import symp_group, clifford_once, merges, pot

r = random.Random(2)
Gp, form = symp_group()
for n in (16, 32, 64, 128, 256):
    for pre in (True, False):
        tot = dis = M = 0
        reps = max(8, 2048 // n)
        for _ in range(reps):
            a, b, c = clifford_once(n, 8 * n, r, Gp, form, pre)
            M += a; tot += b; dis += c
        delta = pot(n)[0] / (2 * n - 3) + 8 * n * 2.0 ** (2 - n)
        print("cliff n=%d %s M=%.0f directions/M=%.3f repeated fraction=%.4f bound delta=%.4f"
              % (n, "precursor" if pre else "forward", M / reps, tot / M, 1 - dis / tot, delta), flush=True)

for n in (16, 64, 256):
    print("merge n=%d fraction=%.5f 1/(2n-3)=%.5f" % (n, merges(n, 200000, r) / 200000, 1 / (2 * n - 3)))
