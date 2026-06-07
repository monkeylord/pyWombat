"""
Base Sigma Protocol for the Wombat blind signature scheme.

Paper reference: Section 3, Fig. 3.

This sigma protocol Π_Σ = (Prove = (Prove_1, Prove_2), Verify = (Verify_1, Verify_2))
allows a prover to demonstrate knowledge of a witness for the relation R_ss ⊆ X^{2κ} × G^2 × {0,1}:

  R_ss = { ((pk_{0,m}, pk_{1,m})_m, (g_0, g_1, b)) |
           (g_0, g_1) ⋆ (pk_{b,i}, pk_{1-b,i}) = (pk_{0,j}, pk_{1,j})
           for some distinct i, j ∈ [κ] }

The full witness includes:
  - x_1, a set element in the same orbit as x_0
  - b ∈ {0,1}^κ, a binary vector
  - (g_{b,i}) ∈ G^{2κ}, group elements
such that pk_{b,i} = g_{b,i} ⋆ x_b  (where x_0 is fixed, x_1 = ι ⋆ x_0).

Properties (Theorem 3.1):
  - Perfect completeness
  - 2-special soundness
  - Honest-Verifier Zero-Knowledge (HVZK)
"""

import secrets
import numpy as np
from .group_action.base import rswap
from .group_action.monomial import GF


def _ensure_gf(a):
    """Ensure a scalar is a GF element."""
    if isinstance(a, (int, np.integer)):
        return GF(int(a))
    return a


def prove_1(ga, sk):
    """
    Prove_1: Generate commitment.

    Args:
        ga: GroupAction instance
        sk: secret key tuple (x1, g0_list, g1_list, b_vector)
            where:
              - x1 is the second base set element
              - g0_list, g1_list are tuples of κ group elements each
              - b_vector is a tuple of κ bits

    Returns:
        com: commitment = ((y_{0,1}, y_{1,1}), ..., (y_{0,μ}, y_{1,μ}))
        st: internal state for Prove_2
    """
    x1, g0_list, g1_list, b_vector = sk
    x0 = ga.base_element()
    kappa = len(b_vector)
    mu = len(b_vector)  # μ = κ for the base sigma protocol

    # Sample h_0, h_1 ← G^μ
    h0 = [ga.sample() for _ in range(mu)]
    h1 = [ga.sample() for _ in range(mu)]

    # For each i ∈ [μ]: (y_{0,i}, y_{1,i}) ← (h_{0,i}, h_{1,i}) ⋆ (x_0, x_1)
    y_pairs = []
    for i in range(mu):
        y0 = ga.act(h0[i], x0)
        y1 = ga.act(h1[i], x1)
        # rswap
        y0, y1 = rswap(y0, y1)
        y_pairs.append((y0, y1))

    state = (h0, h1, g0_list, g1_list, b_vector, x0, x1)
    return y_pairs, state


def prove_2(ga, chall, state):
    """
    Prove_2: Generate response given challenge.

    Args:
        ga: GroupAction instance
        chall: challenge tuple c = (c_1, ..., c_μ) where each c_i ∈ [0, κ-1]
        state: internal state from Prove_1

    Returns:
        s: response = ((s_{0,1}, s_{1,1}), ..., (s_{0,μ}, s_{1,μ}))
    """
    h0, h1, g0_list, g1_list, b_vector, x0, x1 = state
    mu = len(h0)

    s_pairs = []
    for i in range(mu):
        c_i = chall[i]
        bc = b_vector[c_i]  # b_{c(i)}

        # s_{0,i} = h_{b_{c(i)}, i} · g^{-1}_{0, c(i)}
        # s_{1,i} = h_{1-b_{c(i)}, i} · g^{-1}_{1, c(i)}
        if bc == 0:
            s0 = ga.mul(h0[i], ga.inv(g0_list[c_i]))
            s1 = ga.mul(h1[i], ga.inv(g1_list[c_i]))
        else:
            s0 = ga.mul(h1[i], ga.inv(g0_list[c_i]))
            s1 = ga.mul(h0[i], ga.inv(g1_list[c_i]))

        s_pairs.append((s0, s1))

    return s_pairs


def verify_sigma(ga, pk, y_pairs, chall, s_pairs):
    """
    Verify the sigma protocol transcript.

    Paper: Fig. 3, verification accepts iff for all i ∈ [μ]:
      (s_{0,i}, s_{1,i}) ⋆ (pk_{0,c(i)}, pk_{1,c(i)}) =
        (y_{0,i}, y_{1,i}) or (y_{1,i}, y_{0,i})

    Args:
        ga: GroupAction instance
        pk: public key = ((pk_{0,1},...,pk_{0,κ}), (pk_{1,1},...,pk_{1,κ}))
        y_pairs: commitment pairs
        chall: challenge c = (c_1, ..., c_μ)
        s_pairs: response pairs

    Returns:
        True if all checks pass.
    """
    pk0_list, pk1_list = pk
    mu = len(chall)

    for i in range(mu):
        c_i = chall[i]
        pk0 = pk0_list[c_i]
        pk1 = pk1_list[c_i]
        s0, s1 = s_pairs[i]
        y0, y1 = y_pairs[i]

        # Compute (s0, s1) ⋆ (pk_{0,c(i)}, pk_{1,c(i)})
        z0 = ga.act(s0, pk0)
        z1 = ga.act(s1, pk1)

        if not ((ga.equal(z0, y0) and ga.equal(z1, y1)) or
                (ga.equal(z0, y1) and ga.equal(z1, y0))):
            return False

    return True


def hvzk_simulate(ga, pk, chall):
    """
    HVZK simulator for the sigma protocol.

    Paper: HVZK proof in Theorem 3.1.
    The simulator:
    1. Samples s ← G^{2κ} independently.
    2. For each i ∈ [κ]: (y_{0,i}, y_{1,i}) := (s_{0,i}, s_{1,i}) ⋆ (pk_{0,c(i)}, pk_{1,c(i)})
    3. Applies rswap to each pair.
    4. Outputs (y, c, s).
    """
    pk0_list, pk1_list = pk
    mu = len(chall)

    s_pairs = []
    y_pairs = []
    for i in range(mu):
        c_i = chall[i]
        s0 = ga.sample()
        s1 = ga.sample()
        s_pairs.append((s0, s1))

        # Compute y's to satisfy the verification equation
        z0 = ga.act(s0, pk0_list[c_i])
        z1 = ga.act(s1, pk1_list[c_i])
        y0, y1 = rswap(z0, z1)
        y_pairs.append((y0, y1))

    return y_pairs, s_pairs
