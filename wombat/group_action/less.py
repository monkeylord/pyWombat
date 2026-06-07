"""
LESS group action: Monomial matrices acting on generator matrices via RREF.

Paper reference: Section 5.1, Schemes 3 & 4, Appendix A.

Group G = M_n: the group of n×n monomial matrices over F_q
Set X: k×n generator matrices in systematic (RREF) form
Action ⋆: (M, G) ↦ RREF(G · M)

For the LESS instantiation:
  n = 252, k = 126, q = 127
  Public key elements: 13.6 KB each
  Group elements: 472.5 B each

Two fixed base generator matrices X0, X1 serve as the reference elements.
"""

import secrets
import numpy as np
from .base import GroupAction
from .monomial import (
    GF, Q, MonomialMatrix, rref, rref_star,
    canonical_form, is_systematic
)

# LESS parameters as specified in the paper
LESS_N = 252  # code length
LESS_K = 126  # code dimension
LESS_Q = 127  # field size (prime)


def _random_systematic(k, n):
    """Generate a random systematic generator matrix [I_k | A]."""
    A = np.zeros((k, n - k), dtype=object)
    for i in range(k):
        for j in range(n - k):
            A[i, j] = int(GF.Random())
    G = np.zeros((k, n), dtype=object)
    for i in range(k):
        G[i, i] = int(GF(1))
        for j in range(k, n):
            G[i, j] = int(A[i, j - k])
    return G, A


def _bytes_to_int(data):
    """Convert bytes to integer (big-endian)."""
    return int.from_bytes(data, 'big')


class LESSGroupAction(GroupAction):
    """
    LESS (Linear Equivalence Signature Scheme) group action.

    Instantiates the cryptographic group action needed for the Wombat
    blind signature framework using the linear equivalence problem.

    Parameters (from the paper, NIST-1 security level):
      n = 252, k = 126, q = 127 (prime)
    """

    def __init__(self, n=LESS_N, k=LESS_K, q=LESS_Q, x0_data=None, x1_data=None):
        self._n = n
        self._k = k
        self._nk = n - k
        self._q = q

        if x0_data is not None:
            self._x0 = self._deserialize_sys_matrix(x0_data)
        else:
            self._x0, self._x0_A = _random_systematic(self._k, self._n)

        if x1_data is not None:
            self._x1 = self._deserialize_sys_matrix(x1_data)
        else:
            self._x1, self._x1_A = _random_systematic(self._k, self._n)

    @property
    def n(self):
        return self._n

    @property
    def k(self):
        return self._k

    @property
    def nk(self):
        return self._nk

    @property
    def x0(self):
        return self._x0

    @property
    def x1(self):
        return self._x1

    def base_element(self):
        """Return the base element x0."""
        return self._x0

    def act(self, g, x):
        """
        Compute g ⋆ x = RREF(x · g).

        For a generator matrix x (k×n) and monomial matrix g (n×n):
        1. Right-multiply: x · g
        2. Compute RREF to get systematic form.
        """
        if isinstance(x, np.ndarray):
            mat = x
        else:
            mat = np.array(x, dtype=object)

        result = g.act_on_matrix(mat)
        rref_mat, pivots = rref(result, return_pivots=True)

        if len(pivots) == self._k:
            return rref_mat
        else:
            raise ValueError(f"RREF did not produce full-rank systematic form: got {len(pivots)} pivots")

    def sample(self):
        """Sample a random monomial matrix from M_n(F_q^*)."""
        return MonomialMatrix.random(self._n)

    def inv(self, g):
        """Inverse of monomial matrix."""
        return g.inv()

    def identity(self):
        """Identity monomial matrix."""
        return MonomialMatrix.identity(self._n)

    def equal(self, x1, x2):
        """Check if two generator matrices are equal."""
        if isinstance(x1, np.ndarray) and isinstance(x2, np.ndarray):
            return np.array_equal(x1, x2)
        return False

    def mul(self, g1, g2):
        """
        Abstract group multiplication.

        For the group action compatibility (g1·g2)⋆x = g1⋆(g2⋆x)
        where ⋆(g,x) = RREF(x·g), the abstract group product must be:
          g1 · g2 = g2_matrix * g1_matrix
        i.e., standard matrix multiplication in reverse order.
        """
        return g2 * g1

    def serialize_set(self, x):
        """Serialize a systematic generator matrix to bytes.

        For [I_k | A], only serialize A (k × (n-k) entries).
        Each entry in GF(127) fits in 1 byte.
        """
        if isinstance(x, np.ndarray):
            A = x[:, self._k:]
        else:
            A = np.array(x, dtype=object)[:, self._k:]

        data = bytearray()
        for i in range(self._k):
            for j in range(self._nk):
                data.append(int(A[i, j]) % 256)
        return bytes(data)

    def deserialize_set(self, data):
        """Deserialize bytes to a systematic generator matrix."""
        expected_len = self._k * self._nk
        if len(data) != expected_len:
            raise ValueError(f"Expected {expected_len} bytes, got {len(data)}")

        G = np.zeros((self._k, self._n), dtype=object)
        for i in range(self._k):
            G[i, i] = int(GF(1))
            for j in range(self._nk):
                idx = i * self._nk + j
                G[i, self._k + j] = int(GF(data[idx] % self._q))

        return G

    def serialize_group(self, g):
        """Serialize a monomial matrix to bytes.

        Format:
          - n bytes for the permutation (each entry 0-251)
          - n bytes for the diagonal (GF(127) entries, 0-126)
        """
        data = bytearray()
        for p in g.perm:
            data.append(p % 256)
        for d in g.diag:
            data.append(int(d) % 256)
        return bytes(data)

    def deserialize_group(self, data):
        """Deserialize bytes to a monomial matrix."""
        expected_len = self._n * 2
        if len(data) != expected_len:
            raise ValueError(f"Expected {expected_len} bytes, got {len(data)}")

        perm = tuple(data[i] % self._n for i in range(self._n))
        diag = tuple(GF(data[self._n + i] % self._q) for i in range(self._n))
        # Ensure non-zero
        diag = tuple(d if int(d) != 0 else GF(1) for d in diag)

        return MonomialMatrix(perm, diag)

    def name(self):
        return "LESS"

    def export_x0(self):
        """Serialize x0 to bytes for storage with key."""
        return self.serialize_set(self._x0)

    def export_x1(self):
        """Serialize x1 to bytes for storage with key."""
        return self.serialize_set(self._x1)

    def _deserialize_sys_matrix(self, data):
        """Deserialize bytes to a systematic generator matrix from saved key."""
        expected_len = self._k * self._nk
        if len(data) != expected_len:
            raise ValueError(f"Expected {expected_len} bytes, got {len(data)}")
        G = np.zeros((self._k, self._n), dtype=object)
        for i in range(self._k):
            G[i, i] = int(GF(1))
            for j in range(self._nk):
                idx = i * self._nk + j
                G[i, self._k + j] = int(GF(data[idx] % self._q))
        return G


def compute_coset_rep(monomial, ga):
    """
    CosetRep from Proposition 5.2.

    Given a monomial matrix μ ∈ M_n with permutation π, returns the unique
    ordered size-k subset J ⊆ {1,...,n} that is invariant under F-coset
    transformations (F = M_k ⊕ M_{n-k}).

    J = sorted({π(i) : i = 0..k-1}) — the target columns of the first k rows.
    This is F-coset invariant because:
      - Row permutation within first k only reorders these targets
      - Column permutation in last n-k doesn't affect π(i) for i < k if π(i) < k
      - The SET is invariant; sorting makes the representation unique.

    The previous formula π^{-1}(0..k-1) was wrong — it gave source columns
    which change under row permutation within the first k rows.
    """
    J = sorted([monomial.perm[i] for i in range(ga.k)])
    return tuple(J)


def canonical_form_star(ga, G_sys_A, return_mu=True):
    """
    CF* from Section 5.1.

    Like CF but additionally provides a monomial map μ explaining how
    the input code (I|A) is mapped to (I|CF(A)).

    Uses the transformation tracking from canonical_form to build μ ∈ F ⊆ M_n.
    μ acts on (I|A) by right multiplication:
      (I|CF(A)) = RREF((I|A) · μ)

    Returns:
        (A_cf, μ) where μ ∈ F ⊆ M_n maps (I|A) to (I|A_cf).
        If return_mu is False, only returns A_cf.
    """
    from .monomial import canonical_form as cf

    A_cf, xform = cf(G_sys_A, track_transforms=True)
    row_perm, row_scale, col_perm, col_scale = xform

    if return_mu:
        # Build μ ∈ F = M_k ⊕ M_{n-k} from tracked transformations.
        # μ = diag(μ_rows, μ_cols) where:
        #   μ_rows ∈ M_k: acts on the first k coordinates (I_k part)
        #   μ_cols ∈ M_{n-k}: acts on the last n-k coordinates (A part)
        k = G_sys_A.shape[0]
        nk = G_sys_A.shape[1]
        n = k + nk

        # μ_rows: row operations map source row positions to target
        # row_perm[i] = original row now at position i
        row_perm_inv = [0] * k
        for i, p in enumerate(row_perm):
            row_perm_inv[p] = i
        mu_rows_perm = row_perm_inv
        mu_rows_diag = [row_scale[row_perm_inv[i]] for i in range(k)]

        # μ_cols: column operations on the non-systematic part
        # col_perm[j] = original col now at position j
        col_perm_inv = [0] * nk
        for j, p in enumerate(col_perm):
            col_perm_inv[p] = j
        mu_cols_perm = [k + j for j in col_perm_inv]
        mu_cols_diag = [GF(1) / col_scale[col_perm_inv[j]] for j in range(nk)]

        # Full permutation and diagonal for μ ∈ F ⊆ M_n
        full_perm = list(mu_rows_perm) + mu_cols_perm
        full_diag = list(mu_rows_diag) + mu_cols_diag

        mu = MonomialMatrix(tuple(full_perm), tuple(full_diag))
        return A_cf, mu

    return A_cf


def key_rand_star(ga, pk, sigma=None):
    """
    KeyRand* from Section 5.1 (Scheme 2, User 1).

    Given pk = (pk_1, ..., pk_κ) (list of generator matrices),
    sample T_1, ..., T_κ ← G and a permutation σ ← S_κ.
    For each i ∈ [κ]:
      pk'_i, ρ_i ← RREF*(pk_{σ(i)} · T_{σ(i)})
      update T_{σ(i)} ← ρ_i ∘ T_{σ(i)}
      pk'_i, μ ← CF*(pk'_i)
      update T_{σ(i)} ← μ ∘ T_{σ(i)}

    Returns (pk', T_list, σ) where pk' = (pk'_1, ..., pk'_κ) in canonical form.
    
    If sigma is provided, uses that permutation (for consistency across
    pk0/pk1 halves in the compact scheme).
    """
    import random as _random
    rng = _random.SystemRandom()

    kappa = len(pk)
    if sigma is None:
        sigma = list(range(kappa))
        rng.shuffle(sigma)
    else:
        sigma = list(sigma)

    T_list = [ga.sample() for _ in range(kappa)]

    pk_prime = []
    for i in range(kappa):
        idx = sigma[i]
        pk_idx = pk[idx]
        T_idx = T_list[idx]

        # RREF*: pk_{σ(i)} · T_{σ(i)} → systematic
        mat = T_idx.act_on_matrix(pk_idx)
        G_sys, rho_perm = rref_star(mat)
        # rho_perm gives the forward column map: col b of permuted matrix = col rho_perm[b] of original.
        # For MonomialMatrix M=(π,d): G·M has col j = col π^{-1}(j) of G.
        # So we need π = rho_perm^{-1} to get col j = col rho_perm[j] of G.
        rho_perm_inv = [0] * ga.n
        for i, p in enumerate(rho_perm):
            rho_perm_inv[p] = i
        rho = MonomialMatrix(tuple(rho_perm_inv), tuple(GF(1) for _ in range(ga.n)))
        # Compose in standard matrix order: T · P_ρ (T applied first, then P_ρ on the right)
        T_list[idx] = T_idx * rho

        # Extract non-systematic part
        A_mat = G_sys[:, ga.k:]
        A_cf, mu = canonical_form_star(ga, A_mat)
        # Apply CF*: compose μ on the right (applied after ρ)
        T_list[idx] = T_list[idx] * mu
        G_cf = np.zeros((ga.k, ga.n), dtype=object)
        for r in range(ga.k):
            G_cf[r, r] = int(GF(1))
            for c in range(ga.nk):
                G_cf[r, ga.k + c] = int(A_cf[r, c])
        pk_prime.append(G_cf)

    return (pk_prime, T_list, tuple(sigma))
