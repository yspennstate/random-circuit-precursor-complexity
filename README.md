# Circuit complexity of random all-to-all circuits and of their precursors

Yitzchak Shmalo

## Abstract

We study circuits of T Haar random two-qubit gates on uniformly random pairs of n qubits. Write V for such a circuit and C for the least number of two-qubit gates that implement a unitary exactly. When T/n→∞ and T≤ 2^n/n^2 we show that C(V)≥ (1-o(1))T-n/3 with high probability. For the precursor P=V^(†)Z_1V we show that 2|I_T|-4≤ C(P)≤ 2M_T-1, where I_T is the light cone of the first qubit, assumed to have at least four elements, and M_T is the number of gates inside it. It follows that C(P)=(2+o(1))M_T with high probability when T/n→∞ and 2T/n-log n→-∞, that is, before the scrambling time n/2 log n. When T/(n log n)→∞ and T≤ 2^n/n^2 we show that (1-o(1))T-n/3≤ C(P)≤ 2T-n log n+O_(P)(n). The upper bound has the form predicted by the switchback effect, but the lower bounds after the scrambling time do not prove the delay n log n. For programs which call unknown gates forwards and backwards we determine the least number of calls exactly, also with several insertions, and there the delay is a theorem. Finally, for a fixed error smaller than one, with high probability when T/(n log n)→∞ and T≤ 4^n, the approximate complexity of the precursor is at least of order T/log T.

Paper: [random-circuit-precursor-complexity.pdf](random-circuit-precursor-complexity.pdf)

DOI: [10.5281/zenodo.25632195](https://doi.org/10.5281/zenodo.25632195)
