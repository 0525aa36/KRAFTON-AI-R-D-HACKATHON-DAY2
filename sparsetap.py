"""
SparseTap — KRAFTON AI R&D Hackathon Day 2

Key insight: Can't use prod of 64 terms (vanishing gradient).
Instead: Use the FOURIER/WALSH domain.

For a linear recurrence over GF(2):
  seq[n] = XOR_{d in offsets} seq[n-d]  (+ noise)

The tap polynomial p(x) = 1 + x^d1 + ... + x^dS annihilates the sequence.

Key property: If p(x) is the minimal polynomial, then p(x)^2 = p(x^2) in GF(2).
Also: the autocorrelation of the sequence reveals the tap structure.

NEW APPROACH: Use the SPECTRAL method.
Convert each sequence to ±1, compute autocorrelation.
The autocorrelation of an LFSR sequence satisfies the same recurrence.
So we can apply BM to the AUTOCORRELATION (which is less noisy due to averaging).
"""
import os, functools, time
import numpy as np
from collections import Counter
print = functools.partial(print, flush=True)

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "problem2_data.txt")
TEST_PREFIX = "0000010100011010010101100101001110100011110010110011010000111010"
TEST_BITS = np.array([int(c) for c in TEST_PREFIX], dtype=np.int8)

def load_data(path=DATA_PATH):
    seqs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line: seqs.append([int(c) for c in line])
    return np.array(seqs, dtype=np.uint8)

def verify_quick(data, offsets):
    if not offsets: return 0.5
    N, L = data.shape; W = max(offsets)
    err = tot = 0
    for n in range(W, L):
        x = np.zeros(N, dtype=np.uint8)
        for d in offsets: x ^= data[:, n - d]
        err += np.sum(x != data[:, n]); tot += N
    return err / tot

def predict_test(offsets, prefix=TEST_BITS, total_len=256):
    seq = np.zeros(total_len, dtype=np.int8)
    seq[:len(prefix)] = prefix
    for n in range(len(prefix), total_len):
        val = 0
        for d in offsets:
            if n - d >= 0: val ^= seq[n - d]
        seq[n] = val
    return seq[len(prefix):]

# ============================================================
# Approach 1: Autocorrelation + Gaussian Elimination
# ============================================================

def approach_autocorrelation(data, max_d=64):
    """
    1. Compute averaged autocorrelation across all sequences (±1 space)
    2. The autocorrelation satisfies the same LFSR recurrence
    3. Since autocorrelation is averaged over 2000 seqs, noise is reduced
    4. Apply Gaussian elimination to find the recurrence
    """
    print("\n" + "="*60)
    print("APPROACH 1: Autocorrelation Method")
    print("="*60)

    N, L = data.shape
    s = 1 - 2 * data.astype(np.float64)  # ±1 encoding

    # Compute cross-bit correlation matrix
    # R[d] = (1/N) * sum_i (1/(L-d)) * sum_n s_i[n]*s_i[n+d]
    print("  Computing autocorrelation R[d] for d=0..127...")
    max_lag = min(128, L - 1)
    R = np.zeros(max_lag + 1)
    for d in range(max_lag + 1):
        total = 0
        count = 0
        for n in range(L - d):
            total += np.sum(s[:, n] * s[:, n + d])
            count += N
        R[d] = total / count

    print(f"  R[0]={R[0]:.4f}")
    print(f"  Non-trivial correlations (|R[d]| > 0.01):")
    for d in range(1, max_lag + 1):
        if abs(R[d]) > 0.01:
            print(f"    R[{d}] = {R[d]:.4f}")

    # The autocorrelation of a noisy LFSR:
    # R_noisy[d] = (1-2p)^2 * R_clean[d]  for d > 0
    # where p = 0.2, so (1-2*0.2)^2 = 0.36
    # R_clean satisfies the same LFSR recurrence!
    # So R_noisy also satisfies it (scaled version).

    # Apply Gaussian elimination to find the recurrence of R
    # R[n] = c1*R[n-1] + c2*R[n-2] + ... + cW*R[n-W]
    # This is a REAL-valued linear system (not GF(2))!

    print("\n  Solving linear system for recurrence coefficients...")

    # Build system: for each n, R[n] = sum_d c_d * R[n-d]
    # Use n = max_d..max_lag
    # A_mat[row, col] = R[n - col - 1], b_vec[row] = R[n]
    n_eqs = max_lag - max_d
    A_mat = np.zeros((n_eqs, max_d))
    b_vec = np.zeros(n_eqs)
    for i, n in enumerate(range(max_d, max_lag)):
        for d in range(max_d):
            A_mat[i, d] = R[n - d - 1]
        b_vec[i] = R[n]

    # Solve least squares
    c_real, residuals, rank, sv = np.linalg.lstsq(A_mat, b_vec, rcond=None)

    print(f"  Residual norm: {np.sqrt(np.sum((A_mat @ c_real - b_vec)**2)):.6f}")
    print(f"  Coefficients (top by magnitude):")
    sorted_idx = np.argsort(-np.abs(c_real))
    for i in range(min(20, max_d)):
        idx = sorted_idx[i]
        if abs(c_real[idx]) > 0.01:
            print(f"    c[{idx+1}] = {c_real[idx]:.4f}")

    # The recurrence in ±1 space corresponds to multiplication.
    # In GF(2)/XOR space, the tap polynomial has the same structure.
    # The coefficients should be close to ±1 for taps and ~0 for non-taps.
    # Actually, the ±1 autocorrelation recurrence coefficients
    # correspond to the REAL-valued coefficients of the linear predictor.
    # For an LFSR with taps {d1,...,dS}, the clean R satisfies:
    #   R[n] = R[n-d1] + R[n-d2] + ... + R[n-dS]  (in some sense)
    # But this isn't exactly right because we're in ±1 not GF(2).

    # In GF(2), the relation is multiplicative in ±1:
    # s[n] = s[n-d1]*s[n-d2]*...*s[n-dS] * noise
    # Not additive! So autocorrelation approach needs adjustment.

    # ALTERNATIVE: Use the ±1 relation directly.
    # E[s[n] * s[n-d1] * ... * s[n-dS]] = (1-2p) = 0.6

    # The MULTI-POINT correlation for the correct offset set = 0.6
    # For wrong sets = 0 (assuming independence)

    # So we need to find which S-subset gives correlation 0.6
    # This is the original problem...

    # BUT: the autocorrelation R[d] = E[s[n]*s[n-d]] tells us about
    # TWO-point correlations, which arise from the LFSR structure.

    # For a clean LFSR with taps {d1,...,dS}:
    # s[n] = s[n-d1]*...*s[n-dS]
    # R_clean[d] = E[s[n]*s[n+d]] = E[s[n]*s[n+d]]
    # For an m-sequence (maximal length LFSR), R[d] = -1/(2^L-1) for d ≠ 0
    # But our LFSR may not be maximal.

    # With noise: R_noisy[d] = (1-2p) * R_between_noisy[d]
    # Hmm, this gets complicated.

    # Let me try a completely different approach:
    # PAIRWISE SEQUENCE APPROACH
    # For two sequences s1, s2 with same taps but different seeds:
    # s1[n]*s2[n] is NOT useful (different seeds).
    # But within a single sequence:
    # E[s[n]*s[n-d]] depends on the LFSR structure.

    # APPROACH: Just try threshold-based extraction from the autocorrelation
    # The coefficients c_real that are significantly non-zero might indicate taps.

    # Round to GF(2): take positions where |c_real| is large
    threshold = 0.1
    candidate_offsets = sorted([i+1 for i in range(max_d) if abs(c_real[i]) > threshold])
    print(f"\n  Candidate offsets (|c| > {threshold}): {candidate_offsets}")

    if candidate_offsets:
        nr = verify_quick(data, candidate_offsets)
        print(f"  Noise rate: {nr:.4f}")

        # Try subsets
        if nr > 0.3:
            print("  Trying to refine...")
            # Sort by coefficient magnitude, try top-k
            sorted_offsets = sorted(range(max_d), key=lambda i: -abs(c_real[i]))
            for k in range(1, min(17, len(candidate_offsets)+1)):
                trial = sorted([sorted_offsets[i]+1 for i in range(k)])
                nr = verify_quick(data, trial)
                if nr < 0.25:
                    print(f"  FOUND with top-{k}: {trial}, nr={nr:.4f}")
                    return trial
                if k <= 5:
                    print(f"    top-{k}={trial}: nr={nr:.4f}")

    return candidate_offsets

# ============================================================
# Approach 2: Exhaustive low-weight search with fast eval
# ============================================================

def exhaustive_search(data, max_d=64, max_weight=6):
    """Try all offset combinations up to weight max_weight.
    Use vectorized evaluation for speed."""
    print("\n" + "="*60)
    print("APPROACH 2: Exhaustive Low-Weight Search")
    print("="*60)

    N, L = data.shape
    from itertools import combinations

    # Precompute shifted data for fast XOR
    # For offsets d1,..,dS: parity[n] = data[:,n] ^ data[:,n-d1] ^ ... ^ data[:,n-dS]
    # Count matches = sum over n of sum over seqs of (parity==0)

    # Vectorized: for a given set of offsets, compute all parities at once
    def fast_check(offsets):
        W = max(offsets)
        total = 0; match = 0
        for n in range(W, L):
            x = data[:, n].copy()
            for d in offsets:
                x ^= data[:, n - d]
            match += np.sum(x == 0)
            total += N
        return match / total  # should be ~0.8 for correct offsets

    best = None
    best_score = 0.5

    for w in range(1, max_weight + 1):
        n_combos = 1
        for i in range(w):
            n_combos = n_combos * (max_d - i) // (i + 1)
        print(f"\n  Weight {w}: {n_combos} combinations")

        t0 = time.time()
        checked = 0
        for combo in combinations(range(1, max_d + 1), w):
            score = fast_check(list(combo))
            if score > best_score + 0.01:
                best_score = score
                best = list(combo)
                print(f"    {combo}: score={score:.4f}")
            if score > 0.75:
                print(f"    FOUND! {combo}: score={score:.4f}")
                return list(combo)

            checked += 1
            if checked % 10000 == 0:
                elapsed = time.time() - t0
                print(f"    checked {checked}/{n_combos}, {elapsed:.0f}s")

            # Time limit per weight
            if time.time() - t0 > 120:  # 2 min per weight
                print(f"    Time limit reached for weight {w}")
                break

        print(f"  Best at weight {w}: {best}, score={best_score:.4f}")
        if best_score > 0.75:
            break

    return best if best else []

# ============================================================
# Approach 3: Gradient Descent (for report requirement)
# ============================================================

def gd_search(data, max_d=64):
    """GD with relaxed soft-XOR (avoid prod of 64 terms)."""
    print("\n" + "="*60)
    print("APPROACH 3: Gradient Descent")
    print("="*60)
    import torch

    N, L = data.shape; W = max_d
    data_t = torch.tensor(data.astype(np.float32))

    # Instead of prod trick, use ADDITIVE relaxation:
    # In GF(2): XOR is sum mod 2.
    # Relax: compute z = sum_d mask_d * seq[n-d], then P(seq[n]=1) ≈ sigmoid(z)
    # This isn't exactly right but provides gradient signal.

    best_offsets = []; best_nr = 0.5

    for trial in range(10):
        w = torch.randn(max_d) * 0.1 - 3.0
        init_on = np.random.choice(max_d, np.random.randint(2, 12), replace=False)
        with torch.no_grad():
            for j in init_on: w[j] = 3.0
        w.requires_grad_(True)
        opt = torch.optim.Adam([w], lr=0.05)

        # Sample sequences
        seq_idx = np.random.choice(N, min(500, N), replace=False)
        batch = data_t[seq_idx]

        for epoch in range(1000):
            opt.zero_grad()
            mask = torch.sigmoid(w)

            total_loss = 0; count = 0
            # Sample random positions
            positions = np.random.choice(range(W, L), min(50, L-W), replace=False)
            for n in positions:
                lagged = torch.stack([batch[:, n-d] for d in range(1, W+1)], dim=1)
                # Additive model: z = sum(mask * lagged * 2 - mask)
                # XOR is like sum mod 2: use sin^2(pi * sum) as proxy
                weighted = mask.unsqueeze(0) * lagged
                z = weighted.sum(dim=1)  # (bN,)
                # P(bit=1) = 0.5 - 0.5*cos(pi*z) (for integer z, this gives XOR parity)
                p1 = 0.5 - 0.5 * torch.cos(np.pi * z)
                # With noise: P(observed=1) = p1*0.8 + (1-p1)*0.2
                p_obs_1 = p1 * 0.8 + (1 - p1) * 0.2
                target = batch[:, n]
                pc = target * p_obs_1 + (1 - target) * (1 - p_obs_1)
                total_loss += -torch.log(pc + 1e-10).mean()
                count += 1

            loss = total_loss / count + 0.01 * mask.sum()
            loss.backward()
            opt.step()

        m = torch.sigmoid(w).detach().numpy()
        offsets = sorted((np.where(m > 0.5)[0] + 1).tolist())
        if offsets:
            nr = verify_quick(data, offsets)
            if (trial+1) % 3 == 0 or nr < 0.3:
                print(f"  T{trial+1}: {offsets}, nr={nr:.4f}")
            if abs(nr - 0.2) < abs(best_nr - 0.2):
                best_nr = nr; best_offsets = offsets
            if nr < 0.22: break

    print(f"\n  GD best: {best_offsets}, nr={best_nr:.4f}")
    return best_offsets

# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print("Loading data...")
    data = load_data()
    print(f"  {data.shape[0]} sequences, {data.shape[1]} bits each")

    # Approach 1: Autocorrelation
    t0 = time.time()
    offsets1 = approach_autocorrelation(data)
    nr1 = verify_quick(data, offsets1) if offsets1 else 0.5
    print(f"  Autocorr took {time.time()-t0:.0f}s")

    # Approach 2: Exhaustive (up to weight 5)
    t0 = time.time()
    offsets2 = exhaustive_search(data, max_weight=5)
    nr2 = verify_quick(data, offsets2) if offsets2 else 0.5
    print(f"  Exhaustive took {time.time()-t0:.0f}s")

    # Approach 3: GD
    t0 = time.time()
    offsets3 = gd_search(data)
    nr3 = verify_quick(data, offsets3) if offsets3 else 0.5
    print(f"  GD took {time.time()-t0:.0f}s")

    # Choose best
    candidates = [(offsets1, nr1), (offsets2, nr2), (offsets3, nr3)]
    candidates = [(o, n) for o, n in candidates if o]
    if candidates:
        final, nr_final = min(candidates, key=lambda x: abs(x[1] - 0.2))
    else:
        final, nr_final = [], 0.5

    print(f"\n{'='*60}")
    print(f"FINAL OFFSETS: {final}")
    print(f"NOISE RATE: {nr_final:.4f}")
    print(f"{'='*60}")

    if final:
        pred = predict_test(final)
        answer = ''.join(str(x) for x in pred)
        print(f"\nAnswer ({len(answer)} bits):\n{answer}")
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "answer.txt")
        with open(out, "w") as f: f.write(answer)
        print(f"Saved to {out}")
