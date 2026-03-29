"""
Final approach: BM on XOR-denoised sequences.

XOR of two sequences s1, s2:
  r[n] = s1[n] XOR s2[n]
For n >= 64:
  r[n] = XOR_d (s1[n-d] XOR s2[n-d]) XOR (e1[n] XOR e2[n])
       = XOR_d r[n-d] XOR e_combined[n]
  where P(e_combined=0) = 0.8*0.8 + 0.2*0.2 = 0.68

So r satisfies SAME recurrence with noise 0.32 (worse).

XOR of 3 sequences: noise = 0.5 + 0.5*(0.6)^3 = 0.608 → noise 0.392 (even worse!)

So XOR doesn't help. Single sequence (noise 0.2) is best.

BUT: We can use MAJORITY VOTE on the OUTPUT.
For each bit position n (64..255), compute:
  For each candidate c: prediction[n] = XOR_d test[n-d]

WAIT — NEW IDEA!
We have 2000 sequences. For each pair, we get r = s1 XOR s2.
r[0..63] is random (XOR of two random seeds).
r[64..255] satisfies the recurrence with noise 0.32.

BM on r needs a longer noiseless prefix. But r has noise 0.32.
BM will give wrong answer.

ACTUAL NEW IDEA: Use the BM algorithm for NOISY sequences.
Modified BM: find the shortest LFSR consistent with the sequence,
allowing up to 20% errors.

This is the LIST DECODING problem for Reed-Solomon/BCH codes.

Practical approach: Use the Euclidean algorithm variant for noisy LFSR.

Actually, the simplest practical approach is:
For EACH sequence, apply BM to bits 64..255 (192 bits).
The result will be a WRONG polynomial (length ~96 because of noise).
But the TRUE polynomial DIVIDES the BM result!

The true polynomial has degree ≤ 64 and ≤ 16 taps.
The BM polynomial has degree ~96.

GCD of BM polynomials from different sequences should give the true polynomial!

This is because:
- BM(seq_i) = true_poly * error_poly_i
- GCD(BM(seq_i), BM(seq_j)) = true_poly * GCD(error_poly_i, error_poly_j)
- If error polys are random, their GCD is likely 1
- So GCD of multiple BM results → true_poly!
"""
import os, time, functools
import numpy as np
print = functools.partial(print, flush=True)

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "problem2_data.txt")
TEST_PREFIX = "0000010100011010010101100101001110100011110010110011010000111010"
TEST_BITS = np.array([int(c) for c in TEST_PREFIX], dtype=np.uint8)

def load_data(path=DATA_PATH):
    seqs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line: seqs.append([int(c) for c in line])
    return np.array(seqs, dtype=np.uint8)

def berlekamp_massey_gf2(seq):
    """BM algorithm over GF(2). Returns connection polynomial as list of coefficients."""
    n = len(seq)
    c = [1]; b = [1]
    L = 0; m = 1

    for N in range(n):
        d = seq[N]
        for i in range(1, len(c)):
            if i <= N:
                d ^= (c[i] & seq[N - i])

        if d == 0:
            m += 1
        elif 2 * L <= N:
            t = list(c)
            pad = [0] * m
            b_shifted = pad + b
            while len(c) < len(b_shifted):
                c.append(0)
            for i in range(len(b_shifted)):
                c[i] ^= b_shifted[i]
            L = N + 1 - L
            b = t; m = 1
        else:
            pad = [0] * m
            b_shifted = pad + b
            while len(c) < len(b_shifted):
                c.append(0)
            for i in range(len(b_shifted)):
                c[i] ^= b_shifted[i]
            m += 1

    return c, L

def gf2_poly_gcd(a, b):
    """GCD of two polynomials over GF(2). Polys are lists of coefficients."""
    # Remove trailing zeros
    while len(a) > 1 and a[-1] == 0: a = a[:-1]
    while len(b) > 1 and b[-1] == 0: b = b[:-1]

    while len(b) > 1 or (len(b) == 1 and b[0] != 0):
        if len(a) < len(b):
            a, b = b, a
        # a = a mod b (polynomial division over GF(2))
        while len(a) >= len(b) and any(x != 0 for x in a):
            shift = len(a) - len(b)
            for i in range(len(b)):
                a[i + shift] ^= b[i]
            while len(a) > 1 and a[-1] == 0:
                a = a[:-1]
        a, b = b, a

    if len(a) == 0 or all(x == 0 for x in a):
        return b
    return a

def verify_quick(data, offsets):
    if not offsets: return 0.5
    N, L = data.shape; W = max(offsets)
    err = tot = 0
    for n in range(W, L):
        x = np.zeros(N, dtype=np.uint8)
        for d in offsets: x ^= data[:, n - d]
        err += np.sum(x != data[:, n]); tot += N
    return err / tot

def main():
    print("Loading data...")
    data = load_data()
    N, L = data.shape
    print(f"  {N} seqs, {L} bits")

    # Apply BM to each sequence (bits 64..255 = 192 bits)
    print("\nApplying BM to sequences and computing GCD...")

    bm_polys = []
    for i in range(min(N, 200)):  # use first 200 sequences
        seq = data[i, 64:].tolist()  # bits after seed
        poly, lfsr_len = berlekamp_massey_gf2(seq)
        bm_polys.append(poly)
        if i < 5:
            print(f"  Seq {i}: BM degree={len(poly)-1}, LFSR length={lfsr_len}")

    # Compute GCD of all BM polynomials
    print(f"\n  Computing GCD of {len(bm_polys)} polynomials...")
    result = bm_polys[0]
    for i in range(1, len(bm_polys)):
        result = gf2_poly_gcd(list(result), list(bm_polys[i]))
        deg = len(result) - 1
        while deg > 0 and result[deg] == 0:
            deg -= 1
        if (i + 1) % 20 == 0 or i < 10:
            taps = [j for j in range(1, len(result)) if result[j] == 1]
            print(f"    After {i+1} GCDs: degree={deg}, taps={taps[:20]}")
        if deg <= 16:
            print(f"    Converged to degree {deg}!")
            break

    # Extract offsets from GCD polynomial
    # poly = 1 + c_d1*x^d1 + ... + c_dS*x^dS
    # offsets are the positions of nonzero coefficients (except position 0)
    offsets = [j for j in range(1, len(result)) if result[j] == 1]
    print(f"\n  GCD polynomial offsets: {offsets}")

    if offsets and max(offsets) <= 64 and len(offsets) <= 16:
        nr = verify_quick(data, offsets)
        print(f"  Noise rate: {nr:.4f}")

        if nr < 0.25:
            # Predict
            prefix = [int(c) for c in TEST_PREFIX]
            seq = prefix + [0] * 192
            for n in range(64, 256):
                val = 0
                for d in offsets:
                    if n - d >= 0: val ^= seq[n - d]
                seq[n] = val
            answer = ''.join(str(x) for x in seq[64:])
            print(f"\nAnswer ({len(answer)} bits):\n{answer}")
            out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "answer.txt")
            with open(out, "w") as f: f.write(answer)
            print(f"Saved to {out}")
            return
    else:
        print(f"  GCD polynomial too large or invalid: degree={len(result)-1}")

    print("\nGCD approach didn't converge to small polynomial.")

if __name__ == "__main__":
    main()
