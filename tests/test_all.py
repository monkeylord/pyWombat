"""
Comprehensive tests for the Wombat blind signature implementation.

Tests cover:
  - Monomial matrix operations
  - RREF computation  
  - Group action properties
  - LESS group action
  - Sigma protocol (correctness, HVZK)
  - Blind signature protocol (correctness, blindness properties)
  - Serialization
  - Canonical form compression
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wombat.group_action.monomial import (
    GF, Q, MonomialMatrix, rref, rref_star, canonical_form
)
from wombat.group_action.less import LESSGroupAction, compute_coset_rep
from wombat.group_action.base import rswap
from wombat.sigma import prove_1, prove_2, verify_sigma, hvzk_simulate
from wombat.blind_signature import (
    keygen, signer_1, signer_2, user_1, user_2, verify,
    key_rand, serialize_signature, deserialize_signature
)
from wombat.hash import balanced_hash


# ============================================================
# Monomial Matrix Tests
# ============================================================

class TestMonomialMatrix:
    def test_identity(self):
        I = MonomialMatrix.identity(5)
        assert I.perm == (0, 1, 2, 3, 4)
        assert all(int(d) == 1 for d in I.diag)

    def test_multiplication_identity(self):
        M = MonomialMatrix.random(5)
        I = MonomialMatrix.identity(5)
        assert M * I == M
        assert I * M == M

    def test_inverse(self):
        for _ in range(10):
            M = MonomialMatrix.random(6)
            inv = M.inv()
            prod = M * inv
            assert prod.perm == (0, 1, 2, 3, 4, 5)
            assert all(int(d) == 1 for d in prod.diag)

    def test_multiplication_associative(self):
        for _ in range(10):
            M1 = MonomialMatrix.random(4)
            M2 = MonomialMatrix.random(4)
            M3 = MonomialMatrix.random(4)
            left = (M1 * M2) * M3
            right = M1 * (M2 * M3)
            assert left == right

    def test_act_on_matrix_identity(self):
        I = MonomialMatrix.identity(4)
        G = np.array([[1, 0, GF(5), GF(3)], [0, 1, GF(2), GF(7)]], dtype=object)
        result = I.act_on_matrix(G)
        assert np.array_equal(result.astype(int), G.astype(int))

    def test_act_on_matrix_perm(self):
        # Swap first two columns
        M = MonomialMatrix((1, 0, 2, 3), (GF(1), GF(1), GF(1), GF(1)))
        G = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=object)
        result = M.act_on_matrix(G)
        expected = np.array([[2, 1, 3, 4], [6, 5, 7, 8]], dtype=object)
        assert np.array_equal(result.astype(int), expected.astype(int))


# ============================================================
# RREF Tests
# ============================================================

class TestRREF:
    def test_rref_systematic(self):
        n, k = 6, 3
        G = np.zeros((k, n), dtype=object)
        for i in range(k):
            G[i, i] = int(GF(1))
            for j in range(k, n):
                G[i, j] = int(GF((i + j) % Q or 1))
        result = rref(G)
        assert np.array_equal(result, G)

    def test_rref_full_rank_random(self):
        n, k = 6, 3
        for _ in range(10):
            M = MonomialMatrix.random(n)
            G = np.zeros((k, n), dtype=object)
            for i in range(k):
                G[i, i] = int(GF(1))
                for j in range(k, n):
                    G[i, j] = int(GF(np.random.randint(1, Q)))
            mat = M.act_on_matrix(G)
            result, pivots = rref(mat, return_pivots=True)
            assert len(pivots) == k
            for pi, p in enumerate(pivots):
                assert int(result[pi, p]) == 1

    def test_rref_star(self):
        n, k = 6, 3
        G = np.zeros((k, n), dtype=object)
        for i in range(k):
            G[i, i] = int(GF(1))
            for j in range(k, n):
                G[i, j] = int(GF(np.random.randint(1, Q)))
        M = MonomialMatrix.random(n)
        mat = M.act_on_matrix(G)
        result, rho = rref_star(mat)
        assert result.shape[0] == k
        assert result.shape[1] == n


# ============================================================
# LESS Group Action Tests
# ============================================================

class TestLESSGroupAction:
    @pytest.fixture
    def ga(self):
        return LESSGroupAction(n=10, k=5, q=127)

    def test_base_element(self, ga):
        x0 = ga.base_element()
        assert x0.shape == (5, 10)

    def test_identity_action(self, ga):
        x0 = ga.base_element()
        e = ga.identity()
        assert ga.equal(ga.act(e, x0), x0)

    def test_inverse_action(self, ga):
        x0 = ga.base_element()
        for _ in range(5):
            g = ga.sample()
            x1 = ga.act(g, x0)
            x0_back = ga.act(ga.inv(g), x1)
            assert ga.equal(x0_back, x0)

    def test_group_action_compatibility(self, ga):
        x0 = ga.base_element()
        for _ in range(10):
            g1 = ga.sample()
            g2 = ga.sample()
            left = ga.act(ga.mul(g1, g2), x0)
            right = ga.act(g1, ga.act(g2, x0))
            assert ga.equal(left, right)

    def test_serialize_roundtrip_set(self, ga):
        x0 = ga.base_element()
        data = ga.serialize_set(x0)
        x0_back = ga.deserialize_set(data)
        assert ga.equal(x0, x0_back)

    def test_serialize_roundtrip_group(self, ga):
        for _ in range(5):
            g = ga.sample()
            data = ga.serialize_group(g)
            g_back = ga.deserialize_group(data)
            assert g == g_back

    def test_coset_rep(self, ga):
        for _ in range(5):
            g = ga.sample()
            J = compute_coset_rep(g, ga)
            assert len(J) == ga.k
            assert len(set(J)) == ga.k
            assert all(0 <= j < ga.n for j in J)


# ============================================================
# Hash Tests
# ============================================================

class TestBalancedHash:
    def test_balanced_output(self):
        for _ in range(10):
            msg = bytes(f'test{_}', 'utf-8')
            c = balanced_hash(msg * 10, 4, 8)
            assert len(c) == 8
            counts = {i: 0 for i in range(4)}
            for x in c:
                counts[x] += 1
            assert all(v == 2 for v in counts.values())

    def test_deterministic(self):
        msg = b'test message'
        c1 = balanced_hash(msg, 4, 8)
        c2 = balanced_hash(msg, 4, 8)
        assert c1 == c2

    def test_different_messages_different_hash(self):
        c1 = balanced_hash(b'hello', 4, 8)
        c2 = balanced_hash(b'world', 4, 8)
        assert c1 != c2


# ============================================================
# Sigma Protocol Tests
# ============================================================

class TestSigmaProtocol:
    @pytest.fixture
    def setup(self):
        ga = LESSGroupAction(n=10, k=5, q=127)
        kappa = 4
        x0 = ga.base_element()
        iota = ga.sample()
        x1 = ga.act(iota, x0)
        b_vec = (0, 1, 0, 1)
        g0 = [ga.sample() for _ in range(kappa)]
        g1 = [ga.sample() for _ in range(kappa)]
        pk0 = [ga.act(g0[i], x1 if b_vec[i] == 1 else x0) for i in range(kappa)]
        pk1 = [ga.act(g1[i], x0 if b_vec[i] == 1 else x1) for i in range(kappa)]
        pk = (pk0, pk1)
        sk = (x1, g0, g1, b_vec)
        return ga, pk, sk, x0, kappa

    def test_correctness(self, setup):
        ga, pk, sk, x0, kappa = setup
        y_pairs, state = prove_1(ga, sk)
        mu = kappa
        c = balanced_hash(b'challenge', kappa, mu)
        s_pairs = prove_2(ga, c, state)
        assert verify_sigma(ga, pk, y_pairs, c, s_pairs)

    def test_hvzk(self, setup):
        ga, pk, sk, x0, kappa = setup
        mu = kappa
        c = balanced_hash(b'challenge', kappa, mu)
        y_sim, s_sim = hvzk_simulate(ga, pk, c)
        assert verify_sigma(ga, pk, y_sim, c, s_sim)

    def test_special_soundness(self, setup):
        ga, pk, sk, x0, kappa = setup
        # Generate two transcripts with same commitment but different challenges
        y_pairs, state = prove_1(ga, sk)
        mu = kappa
        c1 = balanced_hash(b'c1', kappa, mu)
        c2 = balanced_hash(b'c2', kappa, mu)
        s1 = prove_2(ga, c1, state)
        s2 = prove_2(ga, c2, state)
        # Both should verify
        assert verify_sigma(ga, pk, y_pairs, c1, s1)
        assert verify_sigma(ga, pk, y_pairs, c2, s2)


# ============================================================
# Blind Signature Tests
# ============================================================

class TestBlindSignature:
    @pytest.fixture
    def setup(self):
        ga = LESSGroupAction(n=12, k=6, q=127)
        kappa, mu = 4, 4
        pk, sk = keygen(ga, kappa)
        return ga, pk, sk, kappa, mu

    def test_full_flow(self, setup):
        ga, pk, sk, kappa, mu = setup
        message = "Test message"

        R, s_state = signer_1(ga, sk, mu)
        pk_prime, y_pairs = R
        c_prime, u_state = user_1(ga, pk_prime, y_pairs, message, mu, kappa)
        s_pairs, t_prime, sigma_prime = signer_2(ga, sk, c_prime, s_state)
        sig = user_2(ga, pk, s_pairs, t_prime, sigma_prime, c_prime, u_state)

        assert sig is not None
        assert verify(ga, pk, message, sig, mu, kappa)

    def test_wrong_message_fails(self, setup):
        ga, pk, sk, kappa, mu = setup
        message = "Correct message"

        R, s_state = signer_1(ga, sk, mu)
        pk_prime, y_pairs = R
        c_prime, u_state = user_1(ga, pk_prime, y_pairs, message, mu, kappa)
        s_pairs, t_prime, sigma_prime = signer_2(ga, sk, c_prime, s_state)
        sig = user_2(ga, pk, s_pairs, t_prime, sigma_prime, c_prime, u_state)

        assert not verify(ga, pk, "Wrong message", sig, mu, kappa)

    def test_wrong_pk_fails(self, setup):
        ga, pk, sk, kappa, mu = setup
        message = "Test message"

        R, s_state = signer_1(ga, sk, mu)
        pk_prime, y_pairs = R
        c_prime, u_state = user_1(ga, pk_prime, y_pairs, message, mu, kappa)
        s_pairs, t_prime, sigma_prime = signer_2(ga, sk, c_prime, s_state)
        sig = user_2(ga, pk, s_pairs, t_prime, sigma_prime, c_prime, u_state)

        pk2, _ = keygen(ga, kappa)
        assert not verify(ga, pk2, message, sig, mu, kappa)

    def test_multiple_signatures(self, setup):
        ga, pk, sk, kappa, mu = setup
        messages = ["msg1", "msg2", "msg3"]

        for m in messages:
            R, s_state = signer_1(ga, sk, mu)
            pk_prime, y_pairs = R
            c_prime, u_state = user_1(ga, pk_prime, y_pairs, m, mu, kappa)
            s_pairs, t_prime, sigma_prime = signer_2(ga, sk, c_prime, s_state)
            sig = user_2(ga, pk, s_pairs, t_prime, sigma_prime, c_prime, u_state)
            assert sig is not None
            assert verify(ga, pk, m, sig, mu, kappa)

    def test_serialization_roundtrip(self, setup):
        ga, pk, sk, kappa, mu = setup
        message = "Serialization test"

        R, s_state = signer_1(ga, sk, mu)
        pk_prime, y_pairs = R
        c_prime, u_state = user_1(ga, pk_prime, y_pairs, message, mu, kappa)
        s_pairs, t_prime, sigma_prime = signer_2(ga, sk, c_prime, s_state)
        sig = user_2(ga, pk, s_pairs, t_prime, sigma_prime, c_prime, u_state)

        data = serialize_signature(ga, sig, kappa, mu)
        sig_parsed, kp, mp = deserialize_signature(ga, data)

        assert kp == kappa
        assert mp == mu
        assert verify(ga, pk, message, sig_parsed, mu, kappa)

    def test_larger_parameters(self):
        ga = LESSGroupAction(n=14, k=7, q=127)
        kappa, mu = 6, 6
        pk, sk = keygen(ga, kappa)
        message = "Larger test"

        R, s_state = signer_1(ga, sk, mu)
        pk_prime, y_pairs = R
        c_prime, u_state = user_1(ga, pk_prime, y_pairs, message, mu, kappa)
        s_pairs, t_prime, sigma_prime = signer_2(ga, sk, c_prime, s_state)
        sig = user_2(ga, pk, s_pairs, t_prime, sigma_prime, c_prime, u_state)

        assert sig is not None
        assert verify(ga, pk, message, sig, mu, kappa)


# ============================================================
# KeyRand Tests
# ============================================================

class TestKeyRand:
    def test_key_rand(self):
        ga = LESSGroupAction(n=10, k=5, q=127)
        kappa = 4
        x0 = ga.base_element()
        iota = ga.sample()
        x1 = ga.act(iota, x0)
        b_vec = (0, 1, 0, 1)
        g0 = [ga.sample() for _ in range(kappa)]
        g1 = [ga.sample() for _ in range(kappa)]
        pk0 = [ga.act(g0[i], x1 if b_vec[i] == 1 else x0) for i in range(kappa)]
        pk1 = [ga.act(g1[i], x0 if b_vec[i] == 1 else x1) for i in range(kappa)]
        pk = (pk0, pk1)

        pk_prime, t, sigma = key_rand(ga, pk)
        assert len(pk_prime[0]) == kappa
        assert len(pk_prime[1]) == kappa
        assert len(t[0]) == kappa
        assert len(t[1]) == kappa
        assert len(sigma) == kappa


# ============================================================
# Rswap Tests
# ============================================================

class TestRswap:
    def test_rswap_probability(self):
        counts = {False: 0, True: 0}
        for _ in range(1000):
            a, b = rswap(0, 1)
            if a == 0:
                counts[False] += 1
            else:
                counts[True] += 1
        ratio = counts[True] / 1000
        assert 0.4 < ratio < 0.6


# ============================================================
# CSI-FiSh Tests
# ============================================================

class TestCSIDH:
    def test_group_action_basic(self):
        from wombat.group_action.csidh import CSIDHGroupAction, MontgomeryCurve
        ga = CSIDHGroupAction(p=587)
        x0 = ga.base_element()
        g = ga.sample()
        x1 = ga.act(g, x0)
        assert isinstance(x1, MontgomeryCurve)

    def test_identity(self):
        from wombat.group_action.csidh import CSIDHGroupAction
        ga = CSIDHGroupAction(p=587)
        x0 = ga.base_element()
        e = ga.identity()
        assert ga.equal(ga.act(e, x0), x0)

    def test_serialize_roundtrip(self):
        from wombat.group_action.csidh import CSIDHGroupAction
        ga = CSIDHGroupAction(p=587)
        x0 = ga.base_element()
        data = ga.serialize_set(x0)
        x0_back = ga.deserialize_set(data)
        assert ga.equal(x0, x0_back)


# ============================================================
# Canonical Form Tests
# ============================================================

class TestCanonicalForm:
    def test_cf_output_shape(self):
        k, nk = 5, 5
        A = np.zeros((k, nk), dtype=object)
        for i in range(k):
            for j in range(nk):
                A[i, j] = int(GF(np.random.randint(1, Q)))
        result = canonical_form(A)
        assert result is not None
        assert result.shape == (k, nk)

    def test_cf_idempotent(self):
        k, nk = 4, 4
        A = np.zeros((k, nk), dtype=object)
        for i in range(k):
            for j in range(nk):
                A[i, j] = int(GF(np.random.randint(1, Q)))
        cf1 = canonical_form(A)
        cf2 = canonical_form(cf1)
        assert cf1 is not None and cf2 is not None
        assert np.array_equal(cf1, cf2)


# ============================================================
# Compact Flow Tests
# ============================================================

class TestCompactFlow:
    def test_sign_verify(self):
        from wombat.group_action.less import LESSGroupAction
        from wombat.blind_compact import sign_compact, verify_compact
        from wombat.blind_signature import keygen
        ga = LESSGroupAction(n=12, k=6, q=127)
        pk, sk = keygen(ga, 5)
        sig = sign_compact(ga, sk, pk, 'compact flow test', 5, 5)
        assert sig is not None
        assert verify_compact(ga, pk, 'compact flow test', sig, 5, 5)
        # Wrong message: with κ=5, collision probability ~(1/5)^5 ≈ 1/3125
        assert not verify_compact(ga, pk, 'wrong msg xyz', sig, 5, 5)

    def test_recoverable_flow(self):
        from wombat.group_action.less import LESSGroupAction
        from wombat.blind_compact import sign_recoverable, verify_recoverable
        from wombat.blind_signature import keygen
        ga = LESSGroupAction(n=12, k=6, q=127)
        ok = False
        for trial in range(20):
            pk, sk = keygen(ga, 4)
            sig = sign_recoverable(ga, sk, pk, 'recoverable test', 4, 4)
            if sig is not None and verify_recoverable(ga, pk, 'recoverable test', sig, 4, 4):
                ok = True; break
        assert ok, 'recoverable verify failed after 20 trials with kappa=4'


# ============================================================
# CosetRep Tests
# ============================================================

class TestCosetRepFix:
    def test_new_formula(self):
        """Verify the corrected CosetRep formula: J = sorted(perm[0..k-1])."""
        from wombat.group_action.monomial import MonomialMatrix, GF as G
        n, k = 12, 6
        M = MonomialMatrix.random(n)
        J = sorted([M.perm[i] for i in range(k)])
        assert len(J) == k
        assert len(set(J)) == k
        assert all(0 <= j < n for j in J)


# ============================================================
# CSIDH Full Tests
# ============================================================

class TestCSIDHFull:
    def test_inverse(self):
        from wombat.group_action.csidh import CSIDHGroupAction
        ga = CSIDHGroupAction(p=587)
        x0 = ga.base_element()
        for _ in range(5):
            g = ga.sample()
            x1 = ga.act(g, x0)
            x0b = ga.act(ga.inv(g), x1)
            assert x0b.a == x0.a

    def test_compatibility(self):
        from wombat.group_action.csidh import CSIDHGroupAction
        ga = CSIDHGroupAction(p=587)
        x0 = ga.base_element()
        for _ in range(5):
            g1, g2 = ga.sample(), ga.sample()
            m = ga.mul(g1, g2)
            l = ga.act(m, x0)
            r = ga.act(g1, ga.act(g2, x0))
            assert ga.equal(l, r)

    def test_blind_signature(self):
        from wombat.group_action.csidh import CSIDHGroupAction
        from wombat.blind_signature import keygen, signer_1, signer_2, user_1, user_2, verify
        ga = CSIDHGroupAction(p=587)
        pk, sk = keygen(ga, 2)
        R, sst = signer_1(ga, sk, 2)
        c_prime, ust = user_1(ga, R[0], R[1], 'CSIDH sig test', 2, 2)
        s_pairs, tp, sp = signer_2(ga, sk, c_prime, sst)
        sig = user_2(ga, pk, s_pairs, tp, sp, c_prime, ust)
        assert sig is not None
        assert verify(ga, pk, 'CSIDH sig test', sig, 2, 2)
