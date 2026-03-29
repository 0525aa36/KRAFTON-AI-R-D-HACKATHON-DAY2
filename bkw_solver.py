"""
BKW (Blum-Kalai-Wasserman) Algorithm for LPN (Learning Parity with Noise).

The BKW algorithm solves LPN by iteratively reducing the dimension
through XOR of equations that agree on blocks of coordinates.

Steps:
1. Partition 64 columns into blocks of size b (e.g., b=8 → 8 blocks)
2. For each block, group equations by their values in that block
3. XOR pairs of equations with the same block value → cancels those columns
4. After processing all blocks, remaining equations have fewer active columns
5. Solve the reduced system

With b=8: 2^8=256 groups per block, 64/8=8 rounds.
After 7 rounds: only 8 columns remain, can brute-force 2^8=256.
"""
import os, time, functools
import numpy as np
print = functools.partial(print, flush=True)

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "problem2_data.txt")
TEST_PREFIX = "0000010100011010010101100101001110100011110010110011010000111010"

def load_data(path=DATA_PATH):
    seqs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line: seqs.append([int(c) for c in line])
    return np.array(seqs, dtype=np.uint8)

def build_equations(data, max_d=64):
    N, L = data.shape
    positions = np.arange(max_d, L)
    n_pos = len(positions)
    M = N * n_pos
    A = np.zeros((M, max_d), dtype=np.uint8)
    b = np.zeros(M, dtype=np.uint8)
    for si in range(N):
        s, e = si * n_pos, (si + 1) * n_pos
        b[s:e] = data[si, positions]
        for d in range(max_d):
            A[s:e, d] = data[si, positions - d - 1]
    return A, b

def bkw(A, b, block_size=8):
    """BKW algorithm for LPN over GF(2)."""
    M, n = A.shape
    n_blocks = n // block_size
    last_block = n - n_blocks * block_size

    print(f"  BKW: {M} equations, {n} variables, block_size={block_size}")
    print(f"  {n_blocks} full blocks" + (f" + {last_block} remaining" if last_block else ""))

    current_A = A.copy()
    current_b = b.copy()

    # Process blocks from RIGHT to LEFT (eliminate rightmost columns first)
    for block_idx in range(n_blocks - 1, -1, -1):
        col_start = block_idx * block_size
        col_end = col_start + block_size
        M_cur = current_A.shape[0]

        print(f"\n  Block {block_idx} (cols {col_start}-{col_end-1}): {M_cur} equations")

        # Group equations by their values in this block
        # Block value = integer from block_size bits
        block_vals = np.zeros(M_cur, dtype=np.int64)
        for bit in range(block_size):
            block_vals += current_A[:, col_start + bit].astype(np.int64) << bit

        # For each unique block value, collect equation indices
        from collections import defaultdict
        groups = defaultdict(list)
        for i in range(M_cur):
            groups[block_vals[i]].append(i)

        # XOR pairs within each group → cancels the block columns
        new_rows_A = []
        new_rows_b = []
        for val, indices in groups.items():
            if val == 0:
                # These already have zeros in this block, keep them
                for i in indices:
                    new_rows_A.append(current_A[i])
                    new_rows_b.append(current_b[i])
            else:
                # XOR all pairs (or XOR each with the first one)
                if len(indices) >= 2:
                    ref = indices[0]
                    for j in range(1, len(indices)):
                        new_A = current_A[ref] ^ current_A[indices[j]]
                        new_b_val = current_b[ref] ^ current_b[indices[j]]
                        new_rows_A.append(new_A)
                        new_rows_b.append(new_b_val)

        if not new_rows_A:
            print(f"    No equations remaining!")
            break

        current_A = np.array(new_rows_A, dtype=np.uint8)
        current_b = np.array(new_rows_b, dtype=np.uint8)
        print(f"    After XOR: {current_A.shape[0]} equations")

        # Noise analysis: XOR of two noisy equations
        # Original noise rate p. After XOR: p_new = 2*p*(1-p)
        # p=0.2 → 0.32 → 0.4352 → 0.4916 → ...
        # After k rounds: noise approaches 0.5 quickly!
        # This is the weakness of BKW for high noise.

    # After all blocks: columns 0..(first_block_size-1) remain
    # Plus the last_block columns if any
    remaining_cols = list(range(block_size))  # first block remains
    print(f"\n  After BKW: {current_A.shape[0]} equations, checking remaining columns")

    # Find which columns still have non-zero entries
    active_cols = []
    for j in range(n):
        if np.any(current_A[:, j]):
            active_cols.append(j)
    print(f"  Active columns: {active_cols}")

    if len(active_cols) > 20:
        print(f"  Too many active columns for brute force")
        # Try majority vote on each remaining variable
        return majority_decode(current_A, current_b, n)

    # Brute force over active columns
    return brute_force_remaining(current_A, current_b, active_cols, n)

def majority_decode(A, b, n):
    """For each bit j, estimate c_j by majority vote."""
    M = A.shape[0]
    # For equations where only one column is active, we can determine that bit
    # For general case: try each bit independently

    c = np.zeros(n, dtype=np.uint8)
    for j in range(n):
        # Look at equations where column j is 1 and all others are 0
        mask_j = A[:, j] == 1
        other_cols = np.delete(A, j, axis=1)
        simple = mask_j & (other_cols.sum(axis=1) == 0)
        if np.sum(simple) > 0:
            # c_j = majority of b values for these equations
            c[j] = 1 if np.mean(b[simple]) > 0.5 else 0
            print(f"    col {j}: {np.sum(simple)} simple eqs, c={c[j]}")

    offsets = sorted([j+1 for j in range(n) if c[j]])
    return offsets

def brute_force_remaining(A, b, active_cols, n):
    """Brute force search over active columns."""
    M = A.shape[0]
    k = len(active_cols)
    print(f"  Brute force: {2**k} candidates over {k} active columns")

    best_c = np.zeros(n, dtype=np.uint8)
    best_agree = 0

    for mask in range(1 << k):
        c = np.zeros(n, dtype=np.uint8)
        for i, col in enumerate(active_cols):
            c[col] = (mask >> i) & 1

        pred = (A.astype(np.uint16) @ c.astype(np.uint16)) % 2
        agree = np.mean(pred.astype(np.uint8) == b)

        if agree > best_agree:
            best_agree = agree
            best_c = c.copy()

        if agree > 0.6:
            offsets = sorted([j+1 for j in range(n) if c[j]])
            print(f"    mask={bin(mask)}: agree={agree:.4f}, offsets={offsets}")

    offsets = sorted([j+1 for j in range(n) if best_c[j]])
    print(f"  Best: agree={best_agree:.4f}, offsets={offsets}")
    return offsets

def bkw_varying_block_sizes(A, b):
    """Try BKW with different block sizes."""
    print("\n" + "="*60)
    print("BKW Algorithm for LPN")
    print("="*60)

    # Block size b determines:
    # - Number of rounds: 64/b
    # - Number of groups per round: 2^b
    # - Noise after k rounds: p_k ≈ 0.5 - 0.5*(1-2*0.2)^(2^k) = 0.5 - 0.5*0.6^(2^k)
    #   k=1: 0.32, k=2: 0.435, k=3: 0.492, k=4: 0.4999...
    # With block_size=8 and 8 rounds: noise ≈ 0.5 after 3-4 rounds. Too much!

    # Need LARGER blocks to have FEWER rounds.
    # block_size=16: 4 rounds, noise after 4 = 0.5 - 0.5*0.6^16 ≈ 0.4998
    # Still bad!

    # block_size=32: 2 rounds, noise = 0.5 - 0.5*0.6^4 = 0.435
    # Better! And only 2 rounds.

    # block_size=21: 3 rounds, noise = 0.5 - 0.5*0.6^8 = 0.492
    # block_size=32: 2 rounds, noise = 0.5 - 0.5*0.6^4 = 0.4352

    # Actually the noise accumulation formula:
    # After XORing 2 equations: p' = 2p(1-p) = 2*0.2*0.8 = 0.32
    # After round 2 (XORing already-XORed): p'' = 2*0.32*0.68 = 0.4352
    # After round 3: 2*0.4352*0.5648 = 0.4916
    # So even 3 rounds → noise ~0.49. Barely distinguishable from random.

    # KEY: BKW needs VERY MANY equations to work with high noise.
    # We have 384K. After round 1 with block_size=32:
    # 2^32 groups, but only 384K equations → most groups have 0 or 1 equation!
    # Can't form pairs!

    # With block_size=16: 2^16=65K groups, 384K equations → ~6 per group
    # Can form pairs! After round 1: ~384K * (6-1)/2 ≈ many pairs
    # But noise = 0.32.
    # Round 2: groups for next 16 bits. Still feasible.
    # After round 2: noise = 0.435. Have 32 remaining columns.
    # Can't brute-force 2^32.

    # With block_size=8: 2^8=256 groups, 384K/256 ≈ 1500 per group
    # Round 1: ~1500*1499/2 ≈ 1.1M pairs per group, 256 groups → 280M too many!
    # Take only a few pairs per group.

    # Modified BKW: take only ONE pair per group (or a few)
    # This gives ~256 equations after round 1, noise 0.32
    # Then 256 equations for round 2, etc.
    # But losing equations quickly!

    # PRACTICAL: use block_size=8, take limited pairs
    for block_size in [16, 8]:
        print(f"\n--- Block size = {block_size} ---")
        offsets = bkw_limited(A, b, block_size)
        if offsets:
            return offsets
    return []

def bkw_limited(A, b, block_size=8, max_pairs_per_group=50):
    """BKW with limited pairs per group to manage explosion."""
    M, n = A.shape
    n_blocks = n // block_size

    current_A = A.copy()
    current_b = b.copy()

    for block_idx in range(n_blocks - 1, 0, -1):  # keep first block
        col_start = block_idx * block_size
        col_end = col_start + block_size
        M_cur = current_A.shape[0]

        # Group by block value
        block_vals = np.zeros(M_cur, dtype=np.int64)
        for bit in range(block_size):
            block_vals += current_A[:, col_start + bit].astype(np.int64) << bit

        from collections import defaultdict
        groups = defaultdict(list)
        for i in range(M_cur):
            groups[block_vals[i]].append(i)

        new_A = []
        new_b = []
        for val, indices in groups.items():
            if val == 0:
                for i in indices[:max_pairs_per_group]:
                    new_A.append(current_A[i])
                    new_b.append(current_b[i])
            elif len(indices) >= 2:
                ref = indices[0]
                for j in range(1, min(len(indices), max_pairs_per_group + 1)):
                    new_A.append(current_A[ref] ^ current_A[indices[j]])
                    new_b.append(current_b[ref] ^ current_b[indices[j]])

        if not new_A:
            print(f"  Block {block_idx}: no equations left")
            break

        current_A = np.array(new_A, dtype=np.uint8)
        current_b = np.array(new_b, dtype=np.uint8)
        print(f"  Block {block_idx} (cols {col_start}-{col_end-1}): "
              f"{M_cur} → {current_A.shape[0]} equations")

    # Now only first block's columns should be active
    M_final = current_A.shape[0]
    print(f"\n  Final: {M_final} equations")

    # Check which columns are still active
    active = [j for j in range(n) if np.any(current_A[:, j])]
    print(f"  Active columns: {len(active)} — {active[:20]}...")

    if len(active) <= 24:
        return brute_force_remaining(current_A, current_b, active, n)
    else:
        print(f"  Too many active columns ({len(active)}), trying majority decode")
        return majority_decode(current_A, current_b, n)

def verify_quick(data, offsets):
    if not offsets: return 0.5
    N, L = data.shape; W = max(offsets)
    err = tot = 0
    for n in range(W, L):
        x = np.zeros(N, dtype=np.uint8)
        for d in offsets: x ^= data[:, n - d]
        err += np.sum(x != data[:, n]); tot += N
    return err / tot

if __name__ == "__main__":
    print("Loading data...")
    data = load_data()
    N, L = data.shape
    print(f"  {N} seqs, {L} bits")

    print("Building equations...")
    t0 = time.time()
    A, b = build_equations(data)
    print(f"  {A.shape[0]} equations in {time.time()-t0:.1f}s")

    offsets = bkw_varying_block_sizes(A, b)

    if offsets:
        nr = verify_quick(data, offsets)
        print(f"\nOffsets: {offsets}, noise rate: {nr:.4f}")

        if nr < 0.25:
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
    else:
        print("\nNo solution found.")
