"""
SparseTap — KRAFTON AI R&D Hackathon Day 2
석재민 (109)

6-bit XOR offset discovery from noisy sequences.
Two approaches: (1) ISD, (2) Gradient Descent.
"""
import os, time, functools
import numpy as np
print = functools.partial(print, flush=True)

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "problem2_data.txt")
TEST_PREFIX = "0000010100011010010101100101001110100011110010110011010000111010"

# ============================================================
# Data Loading
# ============================================================

def load_data(path=DATA_PATH):
    seqs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line: seqs.append([int(c) for c in line])
    return np.array(seqs, dtype=np.uint8)

# ============================================================
# Utilities
# ============================================================

def bits_to_uint64(bits):
    val = np.uint64(0)
    for i in range(min(64, len(bits))):
        if bits[i]:
            val |= np.uint64(1) << np.uint64(i)
    return val

def verify_offsets(data, offsets):
    if not offsets: return 0.5
    N, L = data.shape; W = max(offsets)
    err = tot = 0
    for n in range(W, L):
        x = np.zeros(N, dtype=np.uint8)
        for d in offsets: x ^= data[:, n - d]
        err += np.sum(x != data[:, n]); tot += N
    return err / tot

def predict_test(offsets, total_len=256):
    prefix = [int(c) for c in TEST_PREFIX]
    seq = prefix + [0] * (total_len - len(prefix))
    for n in range(len(prefix), total_len):
        val = 0
        for d in offsets:
            if n - d >= 0: val ^= seq[n - d]
        seq[n] = val
    return ''.join(str(x) for x in seq[len(prefix):])

# ============================================================
# Approach 1: Information Set Decoding (ISD)
# ============================================================

def gf2_solve_packed(rows_packed, b_vec, n_cols=64):
    """Solve GF(2) system using packed uint64 rows.
    Returns (particular_solution, kernel_basis) or None."""
    n_rows = len(rows_packed)
    rows = rows_packed.copy().astype(np.uint64)
    b = b_vec.copy().astype(np.uint8)

    pivot_col = [-1] * n_rows
    col_to_row = [-1] * n_cols

    row = 0
    for col in range(n_cols):
        found = -1
        for r in range(row, n_rows):
            if (int(rows[r]) >> col) & 1:
                found = r; break
        if found == -1: continue

        rows[row], rows[found] = rows[found].copy(), rows[row].copy()
        b[row], b[found] = b[found].copy(), b[row].copy()
        pivot_col[row] = col
        col_to_row[col] = row

        for r in range(n_rows):
            if r != row and (int(rows[r]) >> col) & 1:
                rows[r] ^= rows[row]
                b[r] ^= b[row]
        row += 1

    rank = row
    free_cols = [c for c in range(n_cols) if col_to_row[c] == -1]

    x0 = np.zeros(n_cols, dtype=np.uint8)
    for r in range(rank):
        x0[pivot_col[r]] = b[r]

    kernel = []
    for fc in free_cols:
        v = np.zeros(n_cols, dtype=np.uint8)
        v[fc] = 1
        for r in range(rank):
            if (int(rows[r]) >> fc) & 1:
                v[pivot_col[r]] = 1
        kernel.append(v)

    return x0, kernel

def isd_search(data, max_d=64, n_trials=500000, n_sample=60):
    """Information Set Decoding for LPN."""
    print("\n" + "="*60)
    print("APPROACH 1: Information Set Decoding (ISD)")
    print("="*60)

    N, L = data.shape

    # Build packed LPN samples
    print("  Building packed LPN samples...")
    all_a_packed = []
    all_b = []
    for i in range(N):
        for n in range(max_d, L):
            row_bits = np.array([data[i, n - j - 1] for j in range(max_d)], dtype=np.uint8)
            all_a_packed.append(bits_to_uint64(row_bits))
            all_b.append(data[i, n])

    all_a_packed = np.array(all_a_packed, dtype=np.uint64)
    all_b = np.array(all_b, dtype=np.uint8)
    M_total = len(all_b)
    print(f"  Total samples: {M_total}")

    # Build unpacked subset for fast agreement checking
    check_size = min(50000, M_total)
    check_idx = np.random.choice(M_total, check_size, replace=False)
    all_a_unpacked = np.zeros((check_size, 64), dtype=np.uint8)
    for idx_i, orig_i in enumerate(check_idx):
        val = int(all_a_packed[orig_i])
        for j in range(64):
            all_a_unpacked[idx_i, j] = (val >> j) & 1
    check_b = all_b[check_idx]

    def check_agreement(t):
        pred = (all_a_unpacked @ t) % 2
        return np.mean(pred == check_b)

    # ISD main loop
    print(f"  Running ISD: {n_trials} trials, {n_sample} rows per trial")
    t0 = time.time()
    best_agreement = 0.5
    best_offsets = None

    for trial in range(n_trials):
        idx = np.random.choice(M_total, n_sample, replace=False)
        result = gf2_solve_packed(all_a_packed[idx], all_b[idx])
        if result is None: continue

        x0, kernel = result
        if len(kernel) > 10: continue

        for mask in range(1 << len(kernel)):
            t = x0.copy()
            for k in range(len(kernel)):
                if (mask >> k) & 1:
                    t ^= kernel[k]

            weight = int(np.sum(t))
            if weight < 1 or weight > 16: continue

            agreement = check_agreement(t)
            if agreement > best_agreement + 0.01:
                offsets = sorted((np.where(t == 1)[0] + 1).tolist())
                best_agreement = agreement
                best_offsets = offsets
                print(f"  Trial {trial+1}: offsets={offsets}, agree={agreement:.4f}")

            if agreement > 0.75:
                offsets = sorted((np.where(t == 1)[0] + 1).tolist())
                print(f"  FOUND at trial {trial+1}! offsets={offsets}")
                return offsets

        if (trial + 1) % 10000 == 0:
            elapsed = time.time() - t0
            print(f"  {trial+1}/{n_trials} ({elapsed:.0f}s, "
                  f"{(trial+1)/elapsed:.0f}/s) best={best_agreement:.4f}")

    return best_offsets

# ============================================================
# Approach 2: Gradient Descent (numerical method)
# ============================================================

def gd_search(data, max_d=64, epochs=2000, n_trials=10):
    """Gradient descent with soft XOR relaxation."""
    print("\n" + "="*60)
    print("APPROACH 2: Gradient Descent")
    print("="*60)
    import torch

    N, L = data.shape

    # Build equations
    print("  Building equations...")
    rows_A = []; rows_b = []
    for seq in data:
        for n in range(max_d, L):
            rows_A.append([seq[n - d] for d in range(1, max_d + 1)])
            rows_b.append(seq[n])
    A_t = torch.tensor(np.array(rows_A, dtype=np.float32))
    b_t = torch.tensor(np.array(rows_b, dtype=np.float32))
    M = len(rows_b)
    batch_size = min(30000, M)
    print(f"  {M} equations")

    best_offsets = []; best_nr = 0.5

    for trial in range(n_trials):
        w = torch.randn(max_d) * 0.01 - 3.0
        init_on = np.random.choice(max_d, np.random.randint(3, 14), replace=False)
        with torch.no_grad():
            for j in init_on: w[j] = 3.0
        w.requires_grad_(True)
        opt = torch.optim.Adam([w], lr=0.05)

        for epoch in range(epochs):
            opt.zero_grad()
            idx = torch.randint(0, M, (batch_size,))
            mask = torch.sigmoid(w)
            signs = 1 - 2 * mask.unsqueeze(0) * A_t[idx]
            prod = torch.prod(signs, dim=1)
            p0 = 0.5 + 0.5 * prod
            pt0 = p0 * 0.8 + (1 - p0) * 0.2
            pc = (1 - b_t[idx]) * pt0 + b_t[idx] * (1 - pt0)
            loss = -torch.log(pc + 1e-10).mean() + 0.01 * mask.sum()
            loss.backward()
            opt.step()

        m = torch.sigmoid(w).detach().numpy()
        offsets = sorted((np.where(m > 0.5)[0] + 1).tolist())
        if offsets:
            nr = verify_offsets(data, offsets)
            if trial % 3 == 0 or nr < 0.3:
                print(f"  Trial {trial+1}: offsets={offsets}, nr={nr:.4f}")
            if abs(nr - 0.2) < abs(best_nr - 0.2):
                best_nr = nr; best_offsets = offsets
            if nr < 0.22: return best_offsets

    print(f"  GD best: {best_offsets}, nr={best_nr:.4f}")
    return best_offsets

# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print("SparseTap Solver")
    print("="*60)

    print("\nLoading data...")
    data = load_data()
    N, L = data.shape
    print(f"  {N} sequences, {L} bits each")

    # Approach 1: ISD
    t0 = time.time()
    offsets1 = isd_search(data, n_trials=500000, n_sample=60)
    nr1 = verify_offsets(data, offsets1) if offsets1 else 0.5
    print(f"  ISD: offsets={offsets1}, nr={nr1:.4f}, time={time.time()-t0:.0f}s")

    # Approach 2: GD
    t0 = time.time()
    offsets2 = gd_search(data, epochs=1000, n_trials=5)
    nr2 = verify_offsets(data, offsets2) if offsets2 else 0.5
    print(f"  GD: offsets={offsets2}, nr={nr2:.4f}, time={time.time()-t0:.0f}s")

    # Choose best
    candidates = [(offsets1, nr1), (offsets2, nr2)]
    candidates = [(o, n) for o, n in candidates if o]
    if candidates:
        final, nr_final = min(candidates, key=lambda x: abs(x[1] - 0.2))
    else:
        final, nr_final = [], 0.5

    print(f"\n{'='*60}")
    print(f"FINAL OFFSETS: {final}")
    print(f"NOISE RATE: {nr_final:.4f}")
    print(f"{'='*60}")

    if final and nr_final < 0.25:
        answer = predict_test(final)
        print(f"\nAnswer ({len(answer)} bits):\n{answer}")
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "answer.txt")
        with open(out, "w") as f: f.write(answer)
        print(f"Saved to {out}")
    else:
        print("No valid solution found.")
