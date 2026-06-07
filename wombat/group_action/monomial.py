"""
Monomial matrix and finite field primitives for the LESS instantiation.

A monomial matrix M ∈ M_n(F_q) is the product of a permutation matrix P
and a non-singular diagonal matrix D: M = D · P.

Representation: (permutation π: [n]→[n], diagonal d: [d_1,...,d_n] ∈ (F_q^*)^n)
where M[i][j] = d_i if j = π(i), else 0 (1-indexed internally).

Paper reference: Section 2.1, 5.1, Definition 2.1
"""

import random as _random
import galois
import numpy as np


# --- Finite Field ---

# LESS parameters: q = 127 (prime)
Q = 127
GF = galois.GF(Q)


def sample_nz():
    """Sample a uniformly random non-zero element from GF(q)."""
    x = GF.Random()
    while int(x) == 0:
        x = GF.Random()
    return x


# --- Monomial Matrix ---


class MonomialMatrix:
    """
    A monomial matrix over GF(q)^(n×n).

    Represented internally as:
      - perm: tuple of n integers, perm[i] = column of the non-zero in row i
      - diag: tuple of n GF(q)^* elements, diag[i] = value at (i, perm[i])

    The group operation is matrix multiplication, which translates to:
      (π_A, d_A) · (π_B, d_B) = (π_B ∘ π_A, d_A ⊙ (d_B ∘ π_A))
    where ⊙ is pointwise multiplication.

    Inverse:
      (π, d)^{-1} = (π^{-1}, (1/d) ∘ π^{-1})
    """

    __slots__ = ('_n', '_perm', '_diag')

    def __init__(self, perm, diag):
        self._n = len(perm)
        if len(diag) != self._n:
            raise ValueError("perm and diag must have same length")
        self._perm = tuple(perm)
        # Validate permutation: must be a bijection of 0..n-1
        if sorted(self._perm) != list(range(self._n)):
            raise ValueError(
                f"MonomialMatrix permutation must be a bijection of 0..{self._n-1}")
        self._diag = tuple(GF(int(d)) for d in diag)
        if any(int(d) == 0 for d in self._diag):
            raise ValueError("Monomial matrix diagonal entries must be non-zero")

    @property
    def n(self):
        return self._n

    @property
    def perm(self):
        return self._perm

    @property
    def diag(self):
        return self._diag

    @classmethod
    def identity(cls, n):
        """Create identity monomial matrix of size n."""
        return cls(tuple(range(n)), tuple(GF(1) for _ in range(n)))

    @classmethod
    def random(cls, n, rng=None):
        """Sample a uniformly random monomial matrix in M_n(F_q^*)."""
        rng = rng or _random.SystemRandom()
        perm = list(range(n))
        rng.shuffle(perm)
        diag = tuple(sample_nz() for _ in range(n))
        return cls(tuple(perm), diag)

    def __mul__(self, other):
        """Group multiplication: self · other."""
        if not isinstance(other, MonomialMatrix):
            return NotImplemented
        if self._n != other._n:
            raise ValueError("Dimension mismatch")
        # (π_A, d_A) · (π_B, d_B) = (π_B ∘ π_A, d_A ⊙ (d_B ∘ π_A))
        new_perm = tuple(other._perm[self._perm[i]] for i in range(self._n))
        new_diag = tuple(self._diag[i] * other._diag[self._perm[i]] for i in range(self._n))
        return MonomialMatrix(new_perm, new_diag)

    def inv(self):
        """Group inverse: M^{-1} = (π^{-1}, (1/d) ∘ π^{-1})."""
        inv_perm = [0] * self._n
        for i, p in enumerate(self._perm):
            inv_perm[p] = i
        inv_diag = tuple(GF(1) / self._diag[inv_perm[i]] for i in range(self._n))
        return MonomialMatrix(tuple(inv_perm), inv_diag)

    def act_on_matrix(self, mat):
        """
        Right-multiply a generator matrix G (k × n) by this monomial matrix.

        Computes G · M and returns the result (not RREF'd).

        For M = (π, d) where M[i][j] = d_i if j = π(i) else 0:
        (G·M)[a][j] = G[a][π^{-1}(j)] · d_{π^{-1}(j)}
        """
        if not isinstance(mat, np.ndarray):
            mat = np.array(mat)
        if mat.shape[1] != self._n:
            raise ValueError(f"Matrix column count mismatch: {mat.shape[1]} != {self._n}")

        k = mat.shape[0]
        # Compute inverse permutation
        inv_perm = [0] * self._n
        for i, p in enumerate(self._perm):
            inv_perm[p] = i

        result = np.zeros((k, self._n), dtype=object)
        for j in range(self._n):
            src_col = inv_perm[j]
            factor = self._diag[src_col]
            if int(factor) != 0:
                for i in range(k):
                    result[i, j] = int(GF(int(mat[i, src_col])) * factor)
            else:
                for i in range(k):
                    result[i, j] = 0
        return result

    def __repr__(self):
        return f"MonomialMatrix(n={self._n})"

    def __eq__(self, other):
        if not isinstance(other, MonomialMatrix):
            return False
        return self._n == other._n and self._perm == other._perm and self._diag == other._diag

    def __hash__(self):
        return hash((self._n, self._perm, self._diag))


# --- Helper: RREF computation over GF(q) ---


def rref(mat, return_pivots=False):
    """
    Compute Row Reduced Echelon Form over GF(q).

    Args:
        mat: k×n matrix (numpy array or list of lists)
        return_pivots: if True, also return list of pivot column indices

    Returns:
        rref_matrix (k×n) or (rref_matrix, pivots) if return_pivots
    """
    m = np.array(mat, dtype=object)
    k, n = m.shape
    pivots = []

    row = 0
    for col in range(n):
        if row >= k:
            break
        pivot = None
        for r in range(row, k):
            val = GF(int(m[r, col]))
            if int(val) != 0:
                pivot = r
                break
        if pivot is None:
            continue
        pivots.append(col)
        if pivot != row:
            m[[row, pivot]] = m[[pivot, row]].copy()
        inv = GF(1) / GF(int(m[row, col]))
        for c in range(n):
            m[row, c] = int(GF(int(m[row, c])) * inv)
        for r in range(k):
            if r != row:
                factor = GF(int(m[r, col]))
                if int(factor) != 0:
                    for c in range(n):
                        m[r, c] = int(GF(int(m[r, c])) - factor * GF(int(m[row, c])))
        row += 1

    if return_pivots:
        return m, pivots
    return m


def inv_matrix(mat):
    """
    Compute the inverse of a k×k matrix over GF(q).

    Uses Gauss-Jordan elimination on the augmented matrix [mat | I_k].

    Args:
        mat: k×k numpy array over GF(q)

    Returns:
        Inverse matrix (k×k), or raises ValueError if singular.
    """
    m = np.array(mat, dtype=object).copy()
    k = m.shape[0]
    if m.shape[1] != k:
        raise ValueError("Matrix must be square")

    # Augment with identity
    aug = np.zeros((k, 2 * k), dtype=object)
    for i in range(k):
        for j in range(k):
            aug[i, j] = int(m[i, j])
        aug[i, k + i] = int(GF(1))

    # Gaussian elimination
    for col in range(k):
        pivot = None
        for r in range(col, k):
            if int(GF(int(aug[r, col]))) != 0:
                pivot = r
                break
        if pivot is None:
            raise ValueError("Matrix is singular, no inverse")
        if pivot != col:
            aug[[col, pivot]] = aug[[pivot, col]].copy()
        inv = GF(1) / GF(int(aug[col, col]))
        for c in range(2 * k):
            aug[col, c] = int(GF(int(aug[col, c])) * inv)
        for r in range(k):
            if r != col:
                factor = GF(int(aug[r, col]))
                if int(factor) != 0:
                    for c in range(2 * k):
                        aug[r, c] = int(GF(int(aug[r, c])) - factor * GF(int(aug[col, c])))

    # Extract inverse
    inv_mat = np.zeros((k, k), dtype=object)
    for i in range(k):
        for j in range(k):
            inv_mat[i, j] = int(aug[i, k + j])
    return inv_mat


def rref_star(mat):
    """
    RREF* from Section 5.1 (Scheme 2).

    Given a full-rank generator matrix G ∈ F_q^{k×n}, returns a pair (G', ρ)
    such that G' = RREF(G·P_ρ) is systematic (has the form [I_k | A] for some A).

    Algorithm:
      1. Compute plain RREF to determine pivot columns.
      2. If pivots are already [0..k-1], return with identity ρ.
      3. Otherwise, construct column permutation ρ that maps the actual
         pivot columns to positions 0..k-1 and non-pivot columns to k..n-1.
      4. Apply ρ to the ORIGINAL matrix: G_perm[:, j] = G[:, ρ^{-1}(j)].
      5. Compute RREF(G_perm). Now pivots are at [0..k-1] (systematic).
      6. Return (RREF(G_perm), ρ).

    Args:
        mat: k×n matrix over F_q

    Returns:
        (G', ρ) where G' is the systematic RREF matrix and ρ is a permutation
        such that G' = RREF(G · P_ρ)
    """
    orig = np.array(mat, dtype=object).copy()
    k, n = orig.shape

    # Step 1: plain RREF to find pivots
    rref_mat, pivots = rref(orig, return_pivots=True)

    if len(pivots) != k:
        raise ValueError(
            f"Matrix is rank-deficient: expected rank {k}, got {len(pivots)} pivots")

    # Step 2: if pivots are already [0..k-1], done
    if pivots == list(range(k)):
        return rref_mat, tuple(range(n))

    # Step 3: build column permutation ρ
    # ρ maps: position i → column j of original matrix that should be at position i
    # i.e., G·P_ρ has column i = column ρ^{-1}(i) of G
    # We want pivot p_i at position i, so we need ρ(i) = p_i.
    # Equivalently: ρ = [p_0, p_1, ..., p_{k-1}, non_pivots...]
    pivot_set = set(pivots)
    non_pivots = [c for c in range(n) if c not in pivot_set]
    rho = tuple(list(pivots) + non_pivots)

    # Step 4: apply ρ to ORIGINAL matrix: G_perm[a][b] = G[a][ρ(b)]
    # This means column b of G_perm = column ρ(b) of original G
    g_perm = np.zeros((k, n), dtype=object)
    for a in range(k):
        for b in range(n):
            g_perm[a, b] = int(orig[a, rho[b]])

    # Step 5: RREF the permuted matrix
    G_prime = rref(g_perm)

    return G_prime, rho


def is_systematic(mat):
    """Check if a k×n matrix has the form [I_k | A]."""
    k, n = mat.shape
    for i in range(k):
        for j in range(k):
            expected = GF(1) if i == j else GF(0)
            if GF(int(mat[i, j])) != expected:
                return False
    return True


def canonical_form(A, track_transforms=False):
    """
    Compute the canonical form CF(A) for a k×(n-k) matrix A over GF(q).

    Paper reference: Proposition 5.1 [CPS23], Section 5.1.
    F = M_k ⊕ M_{n-k} is the subgroup of block-diagonal monomial matrices.
    Two systematic codes (I|A) and (I|A') are F-equivalent iff
    ∃ M1 ∈ M_k, M2 ∈ M_{n-k} such that A = M1 · A' · M2.

    Under F-equivalence:
      - Rows can be permuted (M1 permutation part) and scaled (M1 diagonal part)
      - Columns can be permuted (M2 permutation part) and scaled (M2 diagonal part)

    The algorithm iteratively:
      1. Scale each non-zero row so its first non-zero entry = 1
      2. Sort rows lexicographically (tie-break by raw tuple comparison)
      3. Scale each non-zero column so its first non-zero entry = 1
      4. Sort columns lexicographically
    Repeat until the matrix stabilizes.

    Key property: CF(A) = CF(A') for any F-equivalent A, A'.

    Args:
        A: k×(n-k) matrix over GF(q)
        track_transforms: if True, also return (row_perms, row_scales,
                          col_perms, col_scales) tracking transformations

    Returns:
        If track_transforms=False: A_cf (canonical form matrix)
        If track_transforms=True: (A_cf, xform_data)
          where xform_data = (row_perm, row_scale, col_perm, col_scale)
    """
    m = np.array(A, dtype=object).copy()
    k, nk = m.shape

    if k == 0 or nk == 0:
        if track_transforms:
            return m, (list(range(k)), [GF(1)]*k, list(range(nk)), [GF(1)]*nk)
        return m

    # Track cumulative transformations
    row_perm = list(range(k))    # row_perm[i] = which original row is now at position i
    row_scale = [GF(1)] * k      # scaling applied to row at position i
    col_perm = list(range(nk))   # col_perm[j] = which original col is now at position j
    col_scale = [GF(1)] * nk     # scaling applied to col at position j

    def _normalize_rows(mat, rp, rs):
        """Scale each row so first non-zero entry = 1."""
        for i in range(mat.shape[0]):
            first_nz = None
            for j in range(mat.shape[1]):
                if int(GF(int(mat[i, j]))) != 0:
                    first_nz = j
                    break
            if first_nz is not None:
                val = GF(int(mat[i, first_nz]))
                if int(val) != 1:
                    inv = GF(1) / val
                    for c in range(mat.shape[1]):
                        mat[i, c] = int(GF(int(mat[i, c])) * inv)
                    rs[i] = rs[i] * val  # original scale = current * val (since we divided)

    def _normalize_cols(mat, cp, cs):
        """Scale each column so first non-zero entry = 1."""
        for j in range(mat.shape[1]):
            first_nz = None
            for i in range(mat.shape[0]):
                if int(GF(int(mat[i, j]))) != 0:
                    first_nz = i
                    break
            if first_nz is not None:
                val = GF(int(mat[first_nz, j]))
                if int(val) != 1:
                    inv = GF(1) / val
                    for r in range(mat.shape[0]):
                        mat[r, j] = int(GF(int(mat[r, j])) * inv)
                    cs[j] = cs[j] * val

    def _lex_key_rows(mat, i):
        """Lexicographic sort key for row i."""
        return tuple(int(GF(int(mat[i, j]))) for j in range(mat.shape[1]))

    def _lex_key_cols(mat, j):
        """Lexicographic sort key for column j."""
        return tuple(int(GF(int(mat[i, j]))) for i in range(mat.shape[0]))

    def _sort_rows(mat, rp, rs):
        """Sort rows lexicographically. Tie-break by current position for determinism."""
        order = sorted(range(mat.shape[0]),
                       key=lambda i: (_lex_key_rows(mat, i), i))
        mat_ = mat[order, :].copy()
        # Permute row tracking
        new_rp = [rp[order[i]] for i in range(len(order))]
        new_rs = [rs[order[i]] for i in range(len(order))]
        for i in range(mat.shape[0]):
            mat[i, :] = mat_[i, :]
        rp[:] = new_rp
        rs[:] = new_rs

    def _sort_cols(mat, cp, cs):
        """Sort columns lexicographically. Tie-break by current position for determinism."""
        order = sorted(range(mat.shape[1]),
                       key=lambda j: (_lex_key_cols(mat, j), j))
        mat_ = mat[:, order].copy()
        new_cp = [cp[order[j]] for j in range(len(order))]
        new_cs = [cs[order[j]] for j in range(len(order))]
        for j in range(mat.shape[1]):
            mat[:, j] = mat_[:, j]
        cp[:] = new_cp
        cs[:] = new_cs

    max_iters = max(k, nk) * 2 + 1
    converged = False
    for _ in range(max_iters):
        prev = m.copy()
        # Column-first: normalize and sort columns, then rows.
        # Column operations (M2) resolve column-scaling/permutation freedom.
        # Row operations (M1) resolve row-scaling/permutation freedom.
        _normalize_cols(m, col_perm, col_scale)
        _sort_cols(m, col_perm, col_scale)
        _normalize_rows(m, row_perm, row_scale)
        _sort_rows(m, row_perm, row_scale)
        if np.array_equal(prev, m):
            converged = True
            break

    if not converged:
        raise RuntimeError(
            f"canonical_form did not converge after {max_iters} iterations "
            f"(k={k}, nk={nk}). Input may be degenerate or the iteration "
            f"limit may need to be increased."
        )

    if track_transforms:
        return m, (tuple(row_perm), tuple(row_scale),
                   tuple(col_perm), tuple(col_scale))
    return m


def canonical_form_bruteforce(A, max_k=6, max_nk=6):
    """
    Brute-force canonical form — guaranteed F-equiv invariant.

    Enumerates all row permutations (k!) and column permutations (nk!),
    normalizes, and returns the lexicographically minimal form.

    Only used for small matrices (k ≤ max_k, nk ≤ max_nk) where
    brute force is feasible. For larger matrices, falls back to
    the iterative canonical_form().

    The lexicographic signature is the flattened tuple of all entries
    in row-major order, after row and column normalization.
    """
    import itertools
    m = np.array(A, dtype=object).copy()
    k, nk = m.shape

    if k == 0 or nk == 0:
        return canonical_form(A)
    if k > max_k or nk > max_nk:
        return canonical_form(A)

    best = None
    best_sig = None

    for row_perm in itertools.permutations(range(k)):
        for col_perm in itertools.permutations(range(nk)):
            # Apply permutations
            mat = m[row_perm, :].copy()
            mat = mat[:, col_perm].copy()

            # Normalize rows (scale first non-zero to 1)
            for i in range(k):
                first = None
                for j in range(nk):
                    if int(GF(int(mat[i, j]))) != 0:
                        first = j; break
                if first is not None:
                    v = GF(int(mat[i, first]))
                    if int(v) != 1:
                        inv = GF(1) / v
                        for c in range(nk):
                            mat[i, c] = int(GF(int(mat[i, c])) * inv)

            # Normalize columns
            for j in range(nk):
                first = None
                for i in range(k):
                    if int(GF(int(mat[i, j]))) != 0:
                        first = i; break
                if first is not None:
                    v = GF(int(mat[first, j]))
                    if int(v) != 1:
                        inv = GF(1) / v
                        for r in range(k):
                            mat[r, j] = int(GF(int(mat[r, j])) * inv)

            # Re-normalize rows (column norm may have disturbed them)
            for i in range(k):
                first = None
                for j in range(nk):
                    if int(GF(int(mat[i, j]))) != 0:
                        first = j; break
                if first is not None:
                    v = GF(int(mat[i, first]))
                    if int(v) != 1:
                        inv = GF(1) / v
                        for c in range(nk):
                            mat[i, c] = int(GF(int(mat[i, c])) * inv)

            sig = tuple(int(GF(int(mat[i, j]))) for i in range(k) for j in range(nk))
            if best_sig is None or sig < best_sig:
                best_sig = sig
                best = mat.copy()

    return best
