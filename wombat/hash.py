"""
Balanced hash function for the Wombat blind signature scheme.

Paper reference: Section 4, Scheme 1.
H: {0,1}* → [κ]^μ must be "balanced": for any message M and i, j ∈ [κ],
the number of occurrences of i in H(M) equals that of j.

Each symbol in [κ] appears exactly α = μ/κ times in the output.
"""

import hashlib


def balanced_hash(message, kappa, mu):
    """
    Compute H(message) → [0, κ-1]^μ where each symbol appears
    exactly α = μ/κ times.

    Uses SHAKE-256 as the underlying hash function, producing a
    pseudorandom permutation of κ*α elements (α copies of each symbol).

    Args:
        message: bytes or string to hash
        kappa: κ, number of distinct symbols (≥ 2)
        mu: μ, total output length; must be divisible by κ

    Returns:
        tuple of μ integers in range [0, κ-1], each appearing κ/μ times.
    """
    if mu % kappa != 0:
        raise ValueError(f"μ ({mu}) must be divisible by κ ({kappa})")
    alpha = mu // kappa

    if isinstance(message, str):
        message = message.encode('utf-8')
    elif not isinstance(message, bytes):
        message = bytes(message)

    # Build the multiset of κ*α elements
    elements = [i for i in range(kappa) for _ in range(alpha)]

    # Use SHAKE-256 to generate the randomness for a Fisher-Yates shuffle
    shake = hashlib.shake_256()
    shake.update(message)
    shake.update(b'wombat_balanced_hash_v1')
    shake.update(kappa.to_bytes(2, 'big'))
    shake.update(mu.to_bytes(2, 'big'))

    rng_bytes = shake.digest(mu * 4 + 64)

    # Fisher-Yates shuffle using the hash-derived randomness
    result = list(elements)
    byte_idx = 0
    for i in range(mu - 1, 0, -1):
        j_range = i + 1
        rand_val = 0
        bytes_needed = (j_range.bit_length() + 7) // 8
        for _ in range(bytes_needed):
            rand_val = (rand_val << 8) | rng_bytes[byte_idx % len(rng_bytes)]
            byte_idx += 1
        j = rand_val % j_range
        result[i], result[j] = result[j], result[i]

    return tuple(result)


def hash_to_challenge(message, pk_bytes, z_bytes, kappa, mu):
    """
    Compute c = H(z, pk'', M) as a balanced challenge.

    Paper specification: c ← H(z, pk'', M), where the hash takes
    commitments z, the randomized public key pk'', and the message M
    as inputs, producing a balanced μ-tuple over [κ].

    Args:
        message: message to sign
        pk_bytes: serialized public key pk''
        z_bytes: serialized commitments z
        kappa: κ
        mu: μ

    Returns:
        challenge tuple of length μ
    """
    if isinstance(message, str):
        message = message.encode('utf-8')

    inner = hashlib.sha256(message + pk_bytes + z_bytes).digest()
    return balanced_hash(inner, kappa, mu)
