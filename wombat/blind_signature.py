"""
Wombat Blind Signature Scheme (Scheme 1).

Paper reference: Scheme 1 (Section 4), Theorem 4.1 (correctness),
Theorem 4.3 (blindness), Theorem 4.4 (unforgeability).

This is a three-move blind signature scheme on top of the base sigma protocol
from Section 3, achieving concurrent security under the standard GAIP.

Terminology:
  κ (kappa)  - number of keys in the public key
  μ (mu)     - number of repetitions
  α (alpha)  - μ / κ, repetitions per key

The scheme uses:
  - KeyRand: randomizes the public key for concurrent security
  - rswap: random swap for witness indistinguishability
  - Balanced hash H: {0,1}* → [κ]^μ
"""

import secrets
import hashlib
import numpy as np
from .group_action.base import rswap
from .hash import balanced_hash
from .sigma import hvzk_simulate, verify_sigma
from .group_action.monomial import GF, MonomialMatrix, rref, canonical_form


# ============================================================
# KeyRand: Public key randomization for concurrent security
# ============================================================

def key_rand(ga, pk):
    """
    KeyRand(pk) from Scheme 1.

    On input a public key pk = ((pk_{0,1},...,pk_{0,κ}), (pk_{1,1},...,pk_{1,κ})),
    sample t = ((t_{0,1},...,t_{0,κ}), (t_{1,1},...,t_{1,κ})) ← G^{2κ} and
    permutation σ ← S_κ, then randomize.

    Returns (pk', t, σ) where:
      pk'_{b,i} = t_{b,σ(i)} ⋆ pk_{b,σ(i)}
    """
    pk0_list, pk1_list = pk
    kappa = len(pk0_list)

    rng = secrets.SystemRandom()
    sigma = list(range(kappa))
    rng.shuffle(sigma)

    t0 = [ga.sample() for _ in range(kappa)]
    t1 = [ga.sample() for _ in range(kappa)]

    pk0_new = [ga.act(t0[sigma[i]], pk0_list[sigma[i]]) for i in range(kappa)]
    pk1_new = [ga.act(t1[sigma[i]], pk1_list[sigma[i]]) for i in range(kappa)]

    return (pk0_new, pk1_new), (t0, t1), tuple(sigma)


def key_rand_apply(ga, pk, t, sigma):
    """Verify/apply KeyRand transformation to check consistency."""
    pk0_list, pk1_list = pk
    kappa = len(pk0_list)
    t0, t1 = t

    pk0_new = []
    pk1_new = []
    for i in range(kappa):
        si = sigma[i]
        pk0_new.append(ga.act(t0[si], pk0_list[si]))
        pk1_new.append(ga.act(t1[si], pk1_list[si]))

    return (pk0_new, pk1_new)


# ============================================================
# Key Generation
# ============================================================

def keygen(ga, kappa):
    """
    KeyGen from Scheme 1.

    Args:
      ga: GroupAction instance
      kappa: κ, number of keys

    Returns:
      (pk, sk) where:
        pk = ((pk_{0,1},...,pk_{0,κ}), (pk_{1,1},...,pk_{1,κ}))
        sk = (ι, (g_{0,1},...,g_{0,κ}), (g_{1,1},...,g_{1,κ}), b)
    """
    x0 = ga.base_element()

    rng = secrets.SystemRandom()
    b_vec = tuple(rng.randint(0, 1) for _ in range(kappa))

    g0_list = [ga.sample() for _ in range(kappa)]
    g1_list = [ga.sample() for _ in range(kappa)]

    # Generate ι ← G and set x_1 ← ι ⋆ x_0
    iota = ga.sample()
    x1 = ga.act(iota, x0)

    pk0_list = []
    pk1_list = []
    for i in range(kappa):
        bi = b_vec[i]
        # pk_{0,i} = g_{0,i} ⋆ x_{b_i}
        pk0_list.append(ga.act(g0_list[i], x1 if bi == 1 else x0))
        # pk_{1,i} = g_{1,i} ⋆ x_{1-b_i}
        pk1_list.append(ga.act(g1_list[i], x0 if bi == 1 else x1))

    pk = (pk0_list, pk1_list)
    sk = (iota, x1, g0_list, g1_list, b_vec)
    return pk, sk


# ============================================================
# Signer
# ============================================================

def signer_1(ga, sk, mu):
    """
    Signer_1 from Scheme 1.

    Args:
      ga: GroupAction instance
      sk: secret key (iota, x1, g0_list, g1_list, b_vec)
      mu: μ, number of repetitions

    Returns:
      (R, state) where:
        R = (pk', y) is the signer's first message
        state: internal state for Signer_2
    """
    iota, x1, g0_list, g1_list, b_vec = sk
    kappa = len(g0_list)
    x0 = ga.base_element()

    # Compute pk', t', σ' ← KeyRand(pk)
    # First need pk from sk
    pk0_list = []
    pk1_list = []
    for i in range(kappa):
        bi = b_vec[i]
        pk0_list.append(ga.act(g0_list[i], x1 if bi == 1 else x0))
        pk1_list.append(ga.act(g1_list[i], x0 if bi == 1 else x1))

    pk = (pk0_list, pk1_list)
    pk_prime, t_prime, sigma_prime = key_rand(ga, pk)

    # Compute (g'_{0,i}, g'_{1,i}) = (t'_{0,σ'(i)}·g_{0,σ'(i)}, t'_{1,σ'(i)}·g_{1,σ'(i)})
    t0_prime, t1_prime = t_prime
    g0_prime = []
    g1_prime = []
    for i in range(kappa):
        si = sigma_prime[i]
        g0_prime.append(ga.mul(t0_prime[si], g0_list[si]))
        g1_prime.append(ga.mul(t1_prime[si], g1_list[si]))

    # Sample h_0, h_1 ← G^μ
    h0 = [ga.sample() for _ in range(mu)]
    h1 = [ga.sample() for _ in range(mu)]

    # Compute y pairs
    y_pairs = []
    for i in range(mu):
        y0 = ga.act(h0[i], x0)
        y1 = ga.act(h1[i], x1)
        y0, y1 = rswap(y0, y1)
        y_pairs.append((y0, y1))

    state = {
        't_prime': t_prime,
        'sigma_prime': sigma_prime,
        'h0': h0,
        'h1': h1,
        'g0_prime': g0_prime,
        'g1_prime': g1_prime,
        'b_vec': b_vec,
        'x0': x0,
        'x1': x1,
        'pk': pk,
        'pk_prime': pk_prime,
    }

    R = (pk_prime, y_pairs)
    return R, state


def signer_2(ga, sk, c_prime, state):
    """
    Signer_2 from Scheme 1.

    Args:
      ga: GroupAction instance
      sk: secret key (not used in the generic version but kept for API consistency)
      c_prime: challenge c' = (c'_1, ..., c'_μ) from the user
      state: internal state from Signer_1

    Returns:
      s_prime: response and t', σ'
    """
    b_vec = state['b_vec']
    sigma_prime = state['sigma_prime']
    h0 = state['h0']
    h1 = state['h1']
    g0_prime = state['g0_prime']
    g1_prime = state['g1_prime']

    mu = len(h0)

    s_pairs = []
    for i_ in range(mu):
        cp = c_prime[i_]
        # b_{σ'(c'_i)}: the bit corresponding to the σ'-permuted index
        bc = b_vec[sigma_prime[int(cp)]]

        if bc == 0:
            s0 = ga.mul(h0[i_], ga.inv(g0_prime[int(cp)]))
            s1 = ga.mul(h1[i_], ga.inv(g1_prime[int(cp)]))
        else:
            s0 = ga.mul(h1[i_], ga.inv(g0_prime[int(cp)]))
            s1 = ga.mul(h0[i_], ga.inv(g1_prime[int(cp)]))

        s_pairs.append((s0, s1))

    return s_pairs, state['t_prime'], state['sigma_prime']


# ============================================================
# User
# ============================================================

def user_1(ga, pk_prime, y_pairs, message, mu, kappa):
    """
    User_1 from Scheme 1.

    Args:
      ga: GroupAction instance
      pk_prime: randomized public key from Signer_1
      y_pairs: commitment pairs from Signer_1
      message: message to sign
      mu: μ
      kappa: κ

    Returns:
      (c_prime, state) where:
        c_prime: challenge to send to Signer_2
        state: internal state for User_2
    """
    rng = secrets.SystemRandom()

    # Compute pk'', t'', σ'' ← KeyRand(pk')
    pk_double_prime, t_double_prime, sigma_double_prime = key_rand(ga, pk_prime)

    # Sample r_0, r_1 ← G^μ and π ← S_μ
    r0 = [ga.sample() for _ in range(mu)]
    r1 = [ga.sample() for _ in range(mu)]

    pi = list(range(mu))
    rng.shuffle(pi)

    # Compute z pairs
    z_pairs = []
    for i in range(mu):
        pi_i = pi[i]
        y0, y1 = y_pairs[pi_i]
        z0 = ga.act(r0[i], y0)
        z1 = ga.act(r1[i], y1)
        z0, z1 = rswap(z0, z1)
        z_pairs.append((z0, z1))

    # Compute c ← H(z, pk'', M)
    # Serialize for hashing
    pk_bytes = _serialize_pk(ga, pk_double_prime)
    z_bytes = _serialize_z(ga, z_pairs)
    msg_bytes = message.encode('utf-8') if isinstance(message, str) else message
    inner = hashlib.sha256(msg_bytes + pk_bytes + z_bytes).digest()
    c = balanced_hash(inner, kappa, mu)

    # c' = (σ''(c_{π^{-1}(1)}), ..., σ''(c_{π^{-1}(μ)}))
    pi_inv = [0] * mu
    for i, p in enumerate(pi):
        pi_inv[p] = i

    c_prime = tuple(sigma_double_prime[c[pi_inv[i]]] for i in range(mu))

    state = {
        'pi': tuple(pi),
        'r0': r0,
        'r1': r1,
        't_double_prime': t_double_prime,
        'sigma_double_prime': sigma_double_prime,
        'pk_prime': pk_prime,
        'pk_double_prime': pk_double_prime,
        'y_pairs': y_pairs,
        'z_pairs': z_pairs,
        'message': message,
        'c': c,
        'c_prime': c_prime,
    }

    return c_prime, state


def user_2(ga, pk_original, s_pairs, t_prime, sigma_prime, c_prime, user_state):
    """
    User_2 from Scheme 1.

    Args:
      ga: GroupAction instance
      pk_original: original public key
      s_pairs: signer's response s'
      t_prime: signer's t'
      sigma_prime: signer's σ'
      c_prime: challenge sent to signer
      user_state: internal state from User_1

    Returns:
      sig: (z, s, t, σ) or None if verification fails
    """
    pi = user_state['pi']
    r0 = user_state['r0']
    r1 = user_state['r1']
    t_double_prime = user_state['t_double_prime']
    sigma_double_prime = user_state['sigma_double_prime']
    y_pairs = user_state['y_pairs']
    z_pairs = user_state['z_pairs']
    c = user_state['c']
    mu = len(pi)
    kappa = len(sigma_prime)

    # Reconstruct pk' from original pk using signer's t', σ'
    pk0_orig, pk1_orig = pk_original
    pk0_prime_check = []
    pk1_prime_check = []
    for i_ in range(kappa):
        si = sigma_prime[i_]
        pk0_prime_check.append(ga.act(t_prime[0][si], pk0_orig[si]))
        pk1_prime_check.append(ga.act(t_prime[1][si], pk1_orig[si]))

    # Verify signer's response against pk'
    for i_ in range(mu):
        cp = int(c_prime[i_])
        s0, s1 = s_pairs[i_]
        pk0 = pk0_prime_check[cp]
        pk1 = pk1_prime_check[cp]

        z0 = ga.act(s0, pk0)
        z1 = ga.act(s1, pk1)

        y0, y1 = y_pairs[i_]

        if not ((ga.equal(z0, y0) and ga.equal(z1, y1)) or
                (ga.equal(z0, y1) and ga.equal(z1, y0))):
            return None

    # Determine d_i bits
    d = []
    for i_ in range(mu):
        pi_i = pi[i_]
        cp_pi = int(c_prime[pi_i])
        s0, s1 = s_pairs[pi_i]
        pk0 = pk0_prime_check[cp_pi]
        pk1 = pk1_prime_check[cp_pi]

        z0 = ga.act(s0, pk0)
        z1 = ga.act(s1, pk1)

        y0, y1 = y_pairs[pi_i]

        if ga.equal(z0, y0) and ga.equal(z1, y1):
            d.append(0)
        else:
            d.append(1)

    # Compute s = ((s_{0,1}, s_{1,1}), ..., (s_{0,μ}, s_{1,μ}))
    t0_dp, t1_dp = t_double_prime
    t0_p = t_prime[0]
    t1_p = t_prime[1]

    s_pairs_out = []
    for i_ in range(mu):
        di = d[i_]
        pi_i = pi[i_]
        cp_pi = int(c_prime[pi_i])

        if di == 0:
            s0 = ga.mul(ga.mul(r0[i_], s_pairs[pi_i][0]),
                        ga.inv(t0_dp[cp_pi]))
            s1 = ga.mul(ga.mul(r1[i_], s_pairs[pi_i][1]),
                        ga.inv(t1_dp[cp_pi]))
        else:
            s0 = ga.mul(ga.mul(r1[i_], s_pairs[pi_i][0]),
                        ga.inv(t0_dp[cp_pi]))
            s1 = ga.mul(ga.mul(r0[i_], s_pairs[pi_i][1]),
                        ga.inv(t1_dp[cp_pi]))

        s_pairs_out.append((s0, s1))

    # Compute t
    t0_out = []
    t1_out = []
    for i_ in range(kappa):
        sdi = sigma_double_prime[i_]
        spsi = sigma_prime[sdi]
        t0_out.append(ga.mul(t0_dp[sdi], t0_p[spsi]))
        t1_out.append(ga.mul(t1_dp[sdi], t1_p[spsi]))

    # σ = σ' ∘ σ''
    # σ(i) = σ'(σ''(i))
    sigma_out = tuple(sigma_prime[sigma_double_prime[i]] for i in range(kappa))

    sig = (z_pairs, s_pairs_out, (t0_out, t1_out), sigma_out)
    return sig


# ============================================================
# Verify
# ============================================================

def verify(ga, pk, message, sig, mu, kappa):
    """
    Verify signature from Scheme 1.

    Args:
      ga: GroupAction instance
      pk: public key = ((pk_{0,1},...,pk_{0,κ}), (pk_{1,1},...,pk_{1,κ}))
      message: original message
      sig: signature (z, s, t, σ)
      mu: μ
      kappa: κ

    Returns:
      True if valid, False otherwise.
    """
    z_pairs, s_pairs, t, sigma = sig
    t0, t1 = t
    pk0_orig, pk1_orig = pk

    # Compute pk = ((t_{0,1}⋆pk_{0,σ(1)}, ...), (t_{1,1}⋆pk_{1,σ(1)}, ...))
    pk0_check = []
    pk1_check = []
    for i_ in range(kappa):
        si = sigma[i_]
        pk0_check.append(ga.act(t0[i_], pk0_orig[si]))
        pk1_check.append(ga.act(t1[i_], pk1_orig[si]))
    pk_check = (pk0_check, pk1_check)

    # Compute c* ← H(z, pk, M)
    pk_bytes = _serialize_pk(ga, pk_check)
    z_bytes = _serialize_z(ga, z_pairs)
    msg_bytes = message.encode('utf-8') if isinstance(message, str) else message
    inner = hashlib.sha256(msg_bytes + pk_bytes + z_bytes).digest()
    c_star = balanced_hash(inner, kappa, mu)

    # Verify: for all i ∈ [μ]:
    # (s_{0,i}, s_{1,i}) ⋆ (pk_{0,c_i}, pk_{1,c_i}) ∈ {(z_{0,i}, z_{1,i}), (z_{1,i}, z_{0,i})}
    for i_ in range(mu):
        ci = c_star[i_]
        s0, s1 = s_pairs[i_]
        pk0 = pk0_check[ci]
        pk1 = pk1_check[ci]

        z0_check = ga.act(s0, pk0)
        z1_check = ga.act(s1, pk1)

        z0, z1 = z_pairs[i_]

        if not ((ga.equal(z0_check, z0) and ga.equal(z1_check, z1)) or
                (ga.equal(z0_check, z1) and ga.equal(z1_check, z0))):
            return False

    return True


# ============================================================
# Serialization helpers
# ============================================================

def _serialize_pk(ga, pk):
    """Serialize public key to bytes."""
    pk0_list, pk1_list = pk
    data = bytearray()
    for x in pk0_list:
        data.extend(ga.serialize_set(x))
    for x in pk1_list:
        data.extend(ga.serialize_set(x))
    return bytes(data)


def _serialize_z(ga, z_pairs):
    """Serialize z pairs to bytes."""
    data = bytearray()
    for z0, z1 in z_pairs:
        data.extend(ga.serialize_set(z0))
        data.extend(ga.serialize_set(z1))
    return bytes(data)


# ============================================================
# Serialization for signatures
# ============================================================

def serialize_signature(ga, sig, kappa, mu):
    """Serialize signature to bytes."""
    z_pairs, s_pairs, t, sigma = sig
    t0, t1 = t

    data = bytearray()

    # kappa (2 bytes), mu (2 bytes)
    data.extend(kappa.to_bytes(2, 'big'))
    data.extend(mu.to_bytes(2, 'big'))

    # z_pairs: 2*mu set elements
    for z0, z1 in z_pairs:
        data.extend(ga.serialize_set(z0))
        data.extend(ga.serialize_set(z1))

    # s_pairs: 2*mu group elements
    for s0, s1 in s_pairs:
        data.extend(ga.serialize_group(s0))
        data.extend(ga.serialize_group(s1))

    # t: 2*kappa group elements
    for g in t0:
        data.extend(ga.serialize_group(g))
    for g in t1:
        data.extend(ga.serialize_group(g))

    # sigma: kappa values
    for s in sigma:
        data.append(s)

    return bytes(data)


def deserialize_signature(ga, data):
    """Deserialize signature from bytes."""
    if len(data) < 4:
        raise ValueError("Signature data too short for header")
    kappa = int.from_bytes(data[0:2], 'big')
    mu = int.from_bytes(data[2:4], 'big')
    offset = 4

    set_size = len(ga.serialize_set(ga.base_element()))
    group_size = len(ga.serialize_group(ga.identity()))

    # Validate total size
    needed = 4 + 2*mu*set_size + 2*mu*group_size + 2*kappa*group_size + kappa
    if len(data) < needed:
        raise ValueError(
            f"Signature data too short: {len(data)} < {needed} bytes needed")

    z_pairs = []
    for _ in range(mu):
        z0 = ga.deserialize_set(data[offset:offset + set_size])
        offset += set_size
        z1 = ga.deserialize_set(data[offset:offset + set_size])
        offset += set_size
        z_pairs.append((z0, z1))

    s_pairs = []
    for _ in range(mu):
        s0 = ga.deserialize_group(data[offset:offset + group_size])
        offset += group_size
        s1 = ga.deserialize_group(data[offset:offset + group_size])
        offset += group_size
        s_pairs.append((s0, s1))

    t0 = []
    t1 = []
    for _ in range(kappa):
        g = ga.deserialize_group(data[offset:offset + group_size])
        offset += group_size
        t0.append(g)
    for _ in range(kappa):
        g = ga.deserialize_group(data[offset:offset + group_size])
        offset += group_size
        t1.append(g)

    sigma = tuple(data[offset + i] for i in range(kappa))

    return (z_pairs, s_pairs, (t0, t1), sigma), kappa, mu
