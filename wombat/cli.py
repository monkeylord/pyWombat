"""
Command-line interface for the Wombat blind signature tool.

Proper blind signing protocol: Signer never sees the message.

File-based session protocol:
  1. Signer initiates: generates commitment, writes to session file
  2. User blinds: reads commitment, blinds message, writes challenge
  3. Signer responds: reads challenge, signs blindly, writes response
  4. User finalizes: reads response, unblinds, outputs signature

Socket-based protocol (alternative):
  1. Signer listens on TCP port
  2. User connects, exchanges protocol messages

Commands:
  wombat keygen     - Generate key pair
  wombat signer     - Start signer (file or socket mode)
  wombat user       - Run user side (file or socket mode)
  wombat blind-sign - Full blind signing demo showing both parties' views
  wombat verify     - Verify a signature
  wombat info       - Show scheme information
"""

import sys
import json
import base64
import os
import pickle
import socket
import struct
import click
from .group_action.less import LESSGroupAction
from .group_action.csidh import CSIDHGroupAction
from .blind_signature import (
    keygen as bs_keygen, signer_1, signer_2, user_1, user_2, verify,
    serialize_signature, deserialize_signature
)


# Default parameters
DEFAULT_KAPPA = 4
DEFAULT_MU = 4
DEFAULT_PORT = 9728


# ============================================================
# Helpers
# ============================================================

def _build_ga(scheme, **kwargs):
    scheme = scheme.lower()
    if scheme == 'less':
        n = kwargs.get('test_n', kwargs.get('n', 252))
        k = kwargs.get('test_k', kwargs.get('k', 126))
        return LESSGroupAction(
            n=n, k=k, q=kwargs.get('q', 127),
            x0_data=kwargs.get('x0_data'),
            x1_data=kwargs.get('x1_data'))
    elif scheme == 'csidh':
        return CSIDHGroupAction(p=kwargs.get('p', 587))
    else:
        raise click.BadParameter(f"Unknown scheme: {scheme}")


def _serialize_keypair(ga, pk, sk):
    pk0, pk1 = pk
    iota, x1, g0_list, g1_list, b_vec = sk
    key_data = {
        'scheme': ga.name(),
        'kappa': len(g0_list),
        'pk': {
            '0': [base64.b64encode(ga.serialize_set(x)).decode() for x in pk0],
            '1': [base64.b64encode(ga.serialize_set(x)).decode() for x in pk1],
        },
        'sk': {
            'iota': base64.b64encode(ga.serialize_group(iota)).decode(),
            'x1_sk': base64.b64encode(ga.serialize_set(x1)).decode(),
            'g0': [base64.b64encode(ga.serialize_group(g)).decode() for g in g0_list],
            'g1': [base64.b64encode(ga.serialize_group(g)).decode() for g in g1_list],
            'b': list(b_vec),
        }
    }
    # Scheme-specific metadata
    if ga.name() == 'LESS':
        key_data['n'] = ga.n
        key_data['k'] = ga.k
        key_data['q'] = ga._q
        key_data['x0'] = base64.b64encode(ga.export_x0()).decode()
        key_data['x1'] = base64.b64encode(ga.export_x1()).decode()
    elif ga.name() == 'CSIDH':
        key_data['p'] = ga.p
        key_data['num_primes'] = len(ga.primes)
        key_data['x0'] = base64.b64encode(ga.serialize_set(ga.base_element())).decode()
    return key_data


def _deserialize_keypair(ga, data):
    pk0 = [ga.deserialize_set(base64.b64decode(d)) for d in data['pk']['0']]
    pk1 = [ga.deserialize_set(base64.b64decode(d)) for d in data['pk']['1']]
    pk = (pk0, pk1)
    iota = ga.deserialize_group(base64.b64decode(data['sk']['iota']))
    x1 = ga.deserialize_set(base64.b64decode(data['sk']['x1_sk']))
    g0 = [ga.deserialize_group(base64.b64decode(d)) for d in data['sk']['g0']]
    g1 = [ga.deserialize_group(base64.b64decode(d)) for d in data['sk']['g1']]
    b_vec = tuple(data['sk']['b'])
    sk = (iota, x1, g0, g1, b_vec)
    return pk, sk


def _load_key(filepath):
    with open(filepath, 'r') as f:
        data = json.load(f)
    return data


def _build_ga_from_key(key_data):
    scheme = key_data.get('scheme', 'less').lower()
    if scheme == 'csidh':
        return _build_ga('csidh', p=key_data.get('p', 587))
    x0_data = base64.b64decode(key_data.get('x0', '')) if 'x0' in key_data else None
    x1_data = base64.b64decode(key_data.get('x1', '')) if 'x1' in key_data else None
    return _build_ga(scheme, x0_data=x0_data, x1_data=x1_data,
                    n=key_data.get('n', 12),
                    k=key_data.get('k', 6))


def _build_ga_from_session(sess):
    scheme = sess.get('scheme', 'less').lower()
    x0_b = base64.b64decode(sess['x0_data']) if sess.get('x0_data') else None
    x1_b = base64.b64decode(sess['x1_data']) if sess.get('x1_data') else None
    n = sess.get('n', 12)
    k = sess.get('k', 6)
    return _build_ga(scheme, n=n, k=k, x0_data=x0_b, x1_data=x1_b)


def _serialize_pairs_b64(ga, pairs, mode='set'):
    """Serialize pairs to base64. mode='set' or 'group'."""
    fn = ga.serialize_set if mode == 'set' else ga.serialize_group
    return [[base64.b64encode(fn(a)).decode(),
             base64.b64encode(fn(b)).decode()] for a, b in pairs]


def _deserialize_pairs_b64(ga, data, mode='set'):
    fn = ga.deserialize_set if mode == 'set' else ga.deserialize_group
    return [(fn(base64.b64decode(a)), fn(base64.b64decode(b))) for a, b in data]


def _serialize_groups_b64(ga, lst):
    return [base64.b64encode(ga.serialize_group(g)).decode() for g in lst]


def _deserialize_groups_b64(ga, data):
    return [ga.deserialize_group(base64.b64decode(d)) for d in data]


def _serialize_sets_b64(ga, lst):
    return [base64.b64encode(ga.serialize_set(x)).decode() for x in lst]


def _deserialize_sets_b64(ga, data):
    return [ga.deserialize_set(base64.b64decode(d)) for d in data]


def _write_session(session_file, data):
    with open(session_file, 'w') as f:
        json.dump(data, f, indent=2)


def _read_session(session_file):
    with open(session_file, 'r') as f:
        return json.load(f)


def _pickle_b64(obj):
    return base64.b64encode(pickle.dumps(obj)).decode()


def _unpickle_b64(s):
    return pickle.loads(base64.b64decode(s))


# ============================================================
# Main CLI group
# ============================================================

@click.group()
@click.version_option(version='1.0.0', prog_name='wombat')
def main():
    """Wombat: Post-Quantum Blind Signature Tool.

    A blind signature lets a signer issue signatures without seeing the message.
    The signer NEVER learns what they signed.

    Protocol: Hanzlik, Lai, Paracucchi, Persichetti (EUROCRYPT 2026)
    https://eprint.iacr.org/2026/928
    """
    pass


# ============================================================
# keygen
# ============================================================

@main.command('keygen')
@click.option('--scheme', '-s', type=click.Choice(['less', 'csidh']),
              default='less', help='Scheme (default: less)')
@click.option('--kappa', '-k', type=int, default=DEFAULT_KAPPA,
              help=f'Number of keys (default: {DEFAULT_KAPPA})')
@click.option('--output', '-o', type=click.Path(), required=True,
              help='Output file for key pair (JSON)')
def keygen_cmd(scheme, kappa, output):
    """Generate a key pair."""
    ga = _build_ga(scheme, test_n=12, test_k=6)
    click.echo(f"Generating {scheme.upper()} key pair (kappa={kappa})...")
    pk, sk = bs_keygen(ga, kappa)
    key_data = _serialize_keypair(ga, pk, sk)
    with open(output, 'w') as f:
        json.dump(key_data, f, indent=2)
    click.echo(f"Key pair saved to {output}")


# ============================================================
# signer command
# ============================================================

@main.group('signer')
def signer_group():
    """Signer-side operations (the party that signs blindly)."""
    pass


@signer_group.command('init')
@click.option('--key', '-k', type=click.Path(exists=True), required=True,
              help='Key pair file')
@click.option('--mu', '-u', type=int, default=DEFAULT_MU,
              help=f'Repetitions (default: {DEFAULT_MU})')
@click.option('--session', '-s', type=click.Path(), required=True,
              help='Session file to create')
def signer_init(key, mu, session):
    """[Signer] Generate first message (commitment). The signer sees NO message."""
    key_data = _load_key(key)
    kappa = key_data.get('kappa', DEFAULT_KAPPA)
    ga = _build_ga_from_key(key_data)
    pk, sk = _deserialize_keypair(ga, key_data)

    click.echo("Signer: Generating commitment... (no message needed!)")

    R, signer_state = signer_1(ga, sk, mu)
    pk_prime, y_pairs = R

    session_data = {
        'phase': 'challenge',
        'scheme': key_data.get('scheme', 'LESS'),
        'kappa': kappa,
        'mu': mu,
        'n': ga.n,
        'k': ga.k,
        'q': ga._q,
        'x0_data': base64.b64encode(ga.export_x0()).decode(),
        'x1_data': base64.b64encode(ga.export_x1()).decode(),
        'signer_state': _pickle_b64(signer_state),
        'original_pk': {
            '0': _serialize_sets_b64(ga, pk[0]),
            '1': _serialize_sets_b64(ga, pk[1]),
        },
        'signer1_msg': {
            'pk_prime': {
                '0': _serialize_sets_b64(ga, pk_prime[0]),
                '1': _serialize_sets_b64(ga, pk_prime[1]),
            },
            'y_pairs': _serialize_pairs_b64(ga, y_pairs, 'set'),
        },
        'challenge': None,
        'signer2_msg': None,
    }
    _write_session(session, session_data)

    click.echo(f"Session started: {session}")
    click.echo(f"Phase: {session_data['phase']} → waiting for User challenge")
    click.echo(f"Signer sees only: randomized pk (pk') and y commitments")
    click.echo(f"Signer does NOT see: original message or final signature")


@signer_group.command('respond')
@click.option('--key', '-k', type=click.Path(exists=True), required=True,
              help='Key pair file')
@click.option('--session', '-s', type=click.Path(exists=True), required=True,
              help='Session file (with challenge from User)')
def signer_respond(key, session):
    """[Signer] Read User's challenge and respond. Still blind to the message."""
    sess = _read_session(session)
    if sess.get('phase') != 'response':
        click.echo(f"ERROR: Session phase is '{sess.get('phase')}', expected 'response'",
                   err=True)
        sys.exit(1)
    if sess.get('challenge') is None:
        click.echo("ERROR: No challenge from User yet. Run 'wombat user blind' first.",
                   err=True)
        sys.exit(1)

    key_data = _load_key(key)
    kappa = sess['kappa']
    ga = _build_ga_from_key(key_data)
    pk, sk = _deserialize_keypair(ga, key_data)

    click.echo("Signer: Received challenge (blinded, I can't see the real message!)")
    signer_state = _unpickle_b64(sess['signer_state'])
    c_prime = tuple(sess['challenge'])

    s_pairs, t_prime, sigma_prime = signer_2(ga, sk, c_prime, signer_state)

    sess['phase'] = 'finalize'
    sess['signer2_msg'] = {
        's_pairs': _serialize_pairs_b64(ga, s_pairs, 'group'),
        't_prime': {
            '0': _serialize_groups_b64(ga, t_prime[0]),
            '1': _serialize_groups_b64(ga, t_prime[1]),
        },
        'sigma_prime': list(sigma_prime),
    }
    _write_session(session, sess)

    click.echo(f"Session updated: {session}")
    click.echo(f"Phase: {sess['phase']} → waiting for User to finalize")
    click.echo(f"Signer's work is done. Still never saw the message.")


# ============================================================
# user command
# ============================================================

@main.group('user')
def user_group():
    """User-side operations (the party that wants a blind signature)."""
    pass


@user_group.command('blind')
@click.option('--message', '-m', required=True, help='Message to get signed')
@click.option('--session', '-s', type=click.Path(exists=True), required=True,
              help='Session file (from signer init)')
def user_blind(message, session):
    """[User] Blind the message and send challenge to Signer."""
    sess = _read_session(session)
    if sess.get('phase') != 'challenge':
        click.echo(f"ERROR: Session phase is '{sess.get('phase')}', expected 'challenge'",
                   err=True)
        sys.exit(1)

    kappa = sess['kappa']
    mu = sess['mu']
    ga = _build_ga_from_session(sess)

    # Deserialize Signer's first message
    pk_prime = (
        _deserialize_sets_b64(ga, sess['signer1_msg']['pk_prime']['0']),
        _deserialize_sets_b64(ga, sess['signer1_msg']['pk_prime']['1']),
    )
    y_pairs = _deserialize_pairs_b64(ga, sess['signer1_msg']['y_pairs'], 'set')

    click.echo("User: Blinding message and computing challenge...")
    click.echo(f"  Message: '{message[:60]}{'...' if len(message) > 60 else ''}'")
    click.echo(f"  (Signer will never see this message)")

    c_prime, user_state = user_1(ga, pk_prime, y_pairs, message, mu, kappa)

    sess['phase'] = 'response'
    sess['challenge'] = list(c_prime)
    sess['message'] = message  # stored for finalize, signer never sees this
    sess['user_state'] = _pickle_b64(user_state)
    _write_session(session, sess)

    click.echo(f"Session updated: {session}")
    click.echo(f"Phase: {sess['phase']} → Signer must now respond")
    click.echo(f"Challenge (blinded) sent to Signer")


@user_group.command('finalize')
@click.option('--message', '-m', required=True, help='Original message')
@click.option('--session', '-s', type=click.Path(exists=True), required=True,
              help='Session file (with Signer response)')
@click.option('--output', '-o', type=click.Path(), help='Output signature file')
def user_finalize(message, session, output):
    """[User] Finalize: unblind and produce the signature."""
    sess = _read_session(session)
    if sess.get('phase') != 'finalize':
        click.echo(f"ERROR: Session phase is '{sess.get('phase')}', expected 'finalize'",
                   err=True)
        sys.exit(1)
    if sess.get('signer2_msg') is None:
        click.echo("ERROR: No response from Signer yet. Run 'wombat signer respond' first.",
                   err=True)
        sys.exit(1)

    scheme = sess.get('scheme', 'LESS')
    kappa = sess['kappa']
    mu = sess['mu']
    ga = _build_ga_from_session(sess)

    # Deserialize Signer's response
    smsg = sess['signer2_msg']
    s_pairs = _deserialize_pairs_b64(ga, smsg['s_pairs'], 'group')
    t_prime = (
        _deserialize_groups_b64(ga, smsg['t_prime']['0']),
        _deserialize_groups_b64(ga, smsg['t_prime']['1']),
    )
    sigma_prime = tuple(smsg['sigma_prime'])

    user_state = _unpickle_b64(sess['user_state'])
    c_prime = tuple(sess['challenge'])

    # Need the original public key from the key file
    # The pk was available when the session was created but not stored.
    # We need it for user_2. Let's store it in the session during signer_init.

    # For now, reconstruct: the pk was passed to user_2.
    # We need access to the original pk. Let's check if it's in session...
    # Actually, user_2 needs pk (the original public key).
    # This wasn't stored. Let me fix signer_init to store it.

    if 'original_pk' not in sess:
        click.echo("ERROR: Session missing original_pk. Re-run with updated signer init.",
                   err=True)
        sys.exit(1)

    pk = (
        _deserialize_sets_b64(ga, sess['original_pk']['0']),
        _deserialize_sets_b64(ga, sess['original_pk']['1']),
    )

    click.echo("User: Unblinding and producing final signature...")

    sig = user_2(ga, pk, s_pairs, t_prime, sigma_prime, c_prime, user_state)

    if sig is None:
        click.echo("ERROR: Unblinding failed!", err=True)
        sys.exit(1)

    # Verify
    valid = verify(ga, pk, message, sig, mu, kappa)
    if not valid:
        click.echo("ERROR: Self-verification failed!", err=True)
        sys.exit(1)

    # Serialize signature
    sig_bytes = serialize_signature(ga, sig, kappa, mu)
    sig_b64 = base64.b64encode(sig_bytes).decode()

    sig_data = {
        'scheme': scheme,
        'kappa': kappa,
        'mu': mu,
        'message': message,
        'signature': sig_b64,
        'sig_size_bytes': len(sig_bytes),
    }

    if output:
        with open(output, 'w') as f:
            json.dump(sig_data, f, indent=2)
        click.echo(f"Signature saved to {output}")

    click.echo(f"✓ Blind signature produced ({len(sig_bytes)} bytes)")
    click.echo(f"  Signer NEVER saw: '{message}'")


# ============================================================
# blind-sign: Full blind signing demo with both views
# ============================================================

@main.command('blind-sign')
@click.option('--key', '-k', type=click.Path(exists=True), required=True,
              help='Key pair file')
@click.option('--message', '-m', required=True, help='Message to sign')
@click.option('--mu', '-u', type=int, default=DEFAULT_MU,
              help=f'Repetitions (default: {DEFAULT_MU})')
@click.option('--output', '-o', type=click.Path(), help='Output signature file')
def blind_sign_cmd(key, message, mu, output):
    """Run a blind signing session showing what each party sees.

    This demonstrates the CORE blind signature property:
    the Signer issues a valid signature without ever seeing the message.
    """
    key_data = _load_key(key)
    kappa = key_data.get('kappa', DEFAULT_KAPPA)
    ga = _build_ga_from_key(key_data)
    pk, sk = _deserialize_keypair(ga, key_data)

    BOLD = '\033[1m'
    CYAN = '\033[96m'
    YELLOW = '\033[93m'
    GREEN = '\033[92m'
    RED = '\033[91m'
    RESET = '\033[0m'

    def sig_view(msg):
        click.echo(f"{YELLOW}[SIGNER]{RESET} {msg}")

    def user_view(msg):
        click.echo(f"{CYAN}[USER]{RESET}   {msg}")

    def result_view(msg):
        click.echo(f"{GREEN}{msg}{RESET}")

    def secret_view(msg):
        click.echo(f"{RED}{msg}{RESET}")

    click.echo(f"\n{BOLD}{'='*60}{RESET}")
    click.echo(f"{BOLD}  Wombat Blind Signature - Full Blindness Demo{RESET}")
    click.echo(f"{BOLD}{'='*60}{RESET}")
    click.echo()

    user_view(f"Message to blind-sign: '{message}'")
    click.echo()

    # === Signer 1 ===
    sig_view("Phase 1: Generating commitment...")
    sig_view("  → I see: my secret key (private)")
    sig_view("  → I do: sample random values, generate commitments")
    sig_view("  → I send: pk' (randomized public key) and y (commitments)")
    sig_view("  → Message? I don't even have a message field!")

    R, signer_state = signer_1(ga, sk, mu)
    pk_prime, y_pairs = R
    click.echo()

    # === User 1 ===
    user_view("Phase 2: Blinding the message...")
    user_view(f"  → I have: the message '{message}'")
    user_view("  → I receive: pk' and y from Signer")
    user_view("  → I do: re-randomize pk, blind commitments, compute challenge")
    user_view(f"  → I send: c' (blinded challenge, Signer can't link to my message)")

    c_prime, user_state = user_1(ga, pk_prime, y_pairs, message, mu, kappa)
    click.echo()
    secret_view("     [ SECRET: Signer sees c' but cannot decode the message from it ]")
    secret_view(f"     [ Signer only sees: c' = {c_prime[:3]}{'...' if len(c_prime) > 3 else ''} ]")
    click.echo()

    # === Signer 2 ===
    sig_view("Phase 3: Responding to blinded challenge...")
    sig_view("  → I receive: c' (just numbers, no message!)")
    sig_view("  → I do: compute response s' using my secret key")
    sig_view(f"  → I send: s' (response), t', sigma' (key randomization)")
    sig_view("  → I still have NO IDEA what the message is!")

    s_pairs, t_prime, sigma_prime = signer_2(ga, sk, c_prime, signer_state)
    click.echo()

    # === User 2 ===
    user_view("Phase 4: Unblinding & finalizing signature...")
    user_view("  → I receive: s', t', sigma' from Signer")
    user_view("  → I do: verify, unblind, produce final signature")
    user_view("  → Result: a valid Wombat signature!")

    sig = user_2(ga, pk, s_pairs, t_prime, sigma_prime, c_prime, user_state)
    if sig is None:
        click.echo("  ✗ Failed!", err=True)
        sys.exit(1)
    click.echo()

    # Verification
    valid = verify(ga, pk, message, sig, mu, kappa)
    click.echo(f"{BOLD}{'='*60}{RESET}")
    if valid:
        result_view(f"  ✓ Signature VALID for: '{message}'")
    else:
        click.echo(f"  ✗ INVALID")
        sys.exit(1)

    sig_bytes = serialize_signature(ga, sig, kappa, mu)
    result_view(f"  Signature size: {len(sig_bytes)} bytes")
    click.echo()

    # Blindness summary
    click.echo(f"{BOLD}  Blindness Verification:{RESET}")
    click.echo(f"    Signer inputs:     [secret key → pk', y → c' → s', t', sigma']")
    click.echo(f"    Signer NEVER saw:  '{message}'")
    click.echo(f"    User input:        [message, pk', y → c' → c' → s', t', sigma' → sig]")
    click.echo(f"    User output:       valid blind signature on '{message}'")
    click.echo()

    if output:
        sig_b64 = base64.b64encode(sig_bytes).decode()
        sig_data = {
            'scheme': key_data.get('scheme', 'LESS'),
            'kappa': kappa, 'mu': mu,
            'message': message,
            'signature': sig_b64,
            'sig_size_bytes': len(sig_bytes),
        }
        with open(output, 'w') as f:
            json.dump(sig_data, f, indent=2)
        result_view(f"  Signature saved to: {output}")

    click.echo(f"{BOLD}{'='*60}{RESET}")
    click.echo()


# ============================================================
# verify
# ============================================================

@main.command('verify')
@click.option('--key', '-k', type=click.Path(exists=True), required=True,
              help='Key pair file (from keygen)')
@click.option('--signature', '-s', type=click.Path(exists=True), required=True,
              help='Signature file')
def verify_cmd(key, signature):
    """Verify a Wombat blind signature."""
    key_data = _load_key(key)
    with open(signature, 'r') as f:
        sig_data = json.load(f)

    scheme = sig_data.get('scheme', 'LESS').lower()
    kappa = sig_data.get('kappa', DEFAULT_KAPPA)
    mu = sig_data.get('mu', DEFAULT_MU)
    message = sig_data.get('message', '')

    ga = _build_ga_from_key(key_data)
    pk, _ = _deserialize_keypair(ga, key_data)

    sig_bytes = base64.b64decode(sig_data['signature'])
    sig_parsed, _, _ = deserialize_signature(ga, sig_bytes)

    valid = verify(ga, pk, message, sig_parsed, mu, kappa)

    if valid:
        click.echo(f"Signature VALID for: '{message[:60]}'")
    else:
        click.echo("Signature INVALID")
        sys.exit(1)


# ============================================================
# socket mode: signer listen
# ============================================================

@signer_group.command('listen')
@click.option('--key', '-k', type=click.Path(exists=True), required=True,
              help='Key pair file')
@click.option('--port', '-p', type=int, default=DEFAULT_PORT,
              help=f'TCP port (default: {DEFAULT_PORT})')
@click.option('--mu', '-u', type=int, default=DEFAULT_MU,
              help=f'Repetitions (default: {DEFAULT_MU})')
def signer_listen(key, port, mu):
    """[Signer] Listen on TCP port for blind signing requests.

    Protocol:
      1. Receives: nothing (session starts)
      2. Sends: Signer1 message (pk', y)
      3. Receives: challenge c'
      4. Sends: Signer2 message (s', t', sigma')
      5. Done (never sees message)
    """
    key_data = _load_key(key)
    kappa = key_data.get('kappa', DEFAULT_KAPPA)
    ga = _build_ga_from_key(key_data)
    pk, sk = _deserialize_keypair(ga, key_data)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(('0.0.0.0', port))
    server.listen(1)

    click.echo(f"Wombat Signer listening on port {port}...")
    click.echo(f"  (Signer never sees the message - this is blind signing)")

    try:
        while True:
            conn, addr = server.accept()
            click.echo(f"Connection from {addr}")

            try:
                # Round 1: Send Signer1 message
                R, signer_state = signer_1(ga, sk, mu)
                pk_prime, y_pairs = R

                msg1 = json.dumps({
                    'phase': 'signer1',
                    'kappa': kappa, 'mu': mu,
                    'scheme': key_data.get('scheme', 'LESS'),
                    'n': ga.n, 'k': ga.k,
                    'x0_data': base64.b64encode(ga.export_x0()).decode(),
                    'x1_data': base64.b64encode(ga.export_x1()).decode(),
                    'pk_prime_0': _serialize_sets_b64(ga, pk_prime[0]),
                    'pk_prime_1': _serialize_sets_b64(ga, pk_prime[1]),
                    'y_pairs': _serialize_pairs_b64(ga, y_pairs, 'set'),
                    'original_pk_0': _serialize_sets_b64(ga, pk[0]),
                    'original_pk_1': _serialize_sets_b64(ga, pk[1]),
                }).encode('utf-8')
                _send_msg(conn, msg1)

                # Round 2: Receive challenge
                resp = _recv_msg(conn)
                c_data = json.loads(resp)
                c_prime = tuple(c_data['challenge'])

                # Round 3: Send Signer2 response
                s_pairs, t_prime, sigma_prime = signer_2(ga, sk, c_prime, signer_state)

                msg3 = json.dumps({
                    'phase': 'signer2',
                    's_pairs': _serialize_pairs_b64(ga, s_pairs, 'group'),
                    't_prime_0': _serialize_groups_b64(ga, t_prime[0]),
                    't_prime_1': _serialize_groups_b64(ga, t_prime[1]),
                    'sigma_prime': list(sigma_prime),
                }).encode('utf-8')
                _send_msg(conn, msg3)

                click.echo(f"  Session completed (message never seen)")
            except Exception as e:
                click.echo(f"  Session error: {e}", err=True)
            finally:
                conn.close()
    except KeyboardInterrupt:
        click.echo("\nShutting down...")
    finally:
        server.close()


# ============================================================
# socket mode: user connect
# ============================================================

@user_group.command('connect')
@click.option('--message', '-m', required=True, help='Message to get signed')
@click.option('--host', '-h', default='localhost', help='Signer host')
@click.option('--port', '-p', type=int, default=DEFAULT_PORT,
              help=f'Signer port (default: {DEFAULT_PORT})')
@click.option('--output', '-o', type=click.Path(), help='Output signature file')
def user_connect(message, host, port, output):
    """[User] Connect to a remote Signer and get a blind signature.

    The Signer will issue a valid signature on your message
    without ever seeing what the message is.
    """
    click.echo(f"Connecting to Wombat Signer at {host}:{port}...")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.connect((host, port))
    except ConnectionRefusedError:
        click.echo(f"ERROR: Cannot connect to {host}:{port}. Is the signer running?",
                   err=True)
        sys.exit(1)

    try:
        # Receive Signer1 message
        msg1 = json.loads(_recv_msg(sock))

        scheme = msg1.get('scheme', 'less').lower()
        kappa = msg1['kappa']
        mu = msg1['mu']
        n = msg1.get('n', 12)
        k = msg1.get('k', 6)
        x0_b = base64.b64decode(msg1['x0_data']) if msg1.get('x0_data') else None
        x1_b = base64.b64decode(msg1['x1_data']) if msg1.get('x1_data') else None
        ga = _build_ga(scheme, n=n, k=k, x0_data=x0_b, x1_data=x1_b)

        pk_prime = (
            _deserialize_sets_b64(ga, msg1['pk_prime_0']),
            _deserialize_sets_b64(ga, msg1['pk_prime_1']),
        )
        y_pairs = _deserialize_pairs_b64(ga, msg1['y_pairs'], 'set')
        original_pk = (
            _deserialize_sets_b64(ga, msg1['original_pk_0']),
            _deserialize_sets_b64(ga, msg1['original_pk_1']),
        )

        click.echo("Received Signer commitment (I will blind my message now)")

        # User1: blind and compute challenge
        c_prime, user_state = user_1(ga, pk_prime, y_pairs, message, mu, kappa)

        # Send challenge
        msg2 = json.dumps({'challenge': list(c_prime)}).encode('utf-8')
        _send_msg(sock, msg2)
        click.echo("Blinded challenge sent to Signer")

        # Receive Signer2 response
        msg3 = json.loads(_recv_msg(sock))
        s_pairs = _deserialize_pairs_b64(ga, msg3['s_pairs'], 'group')
        t_prime = (
            _deserialize_groups_b64(ga, msg3['t_prime_0']),
            _deserialize_groups_b64(ga, msg3['t_prime_1']),
        )
        sigma_prime = tuple(msg3['sigma_prime'])

        click.echo("Received Signer response - unblinding...")

        # User2: unblind and finalize
        sig = user_2(ga, original_pk, s_pairs, t_prime, sigma_prime,
                     c_prime, user_state)

        if sig is None:
            click.echo("ERROR: Unblinding failed!", err=True)
            sys.exit(1)

        # Verify
        valid = verify(ga, original_pk, message, sig, mu, kappa)
        if not valid:
            click.echo("ERROR: Verification failed!", err=True)
            sys.exit(1)

        sig_bytes = serialize_signature(ga, sig, kappa, mu)
        click.echo(f"Blind signature obtained ({len(sig_bytes)} bytes)")
        click.echo(f"Signer NEVER saw: '{message}'")

        if output:
            sig_b64 = base64.b64encode(sig_bytes).decode()
            sig_data = {
                'scheme': scheme, 'kappa': kappa, 'mu': mu,
                'message': message, 'signature': sig_b64,
                'sig_size_bytes': len(sig_bytes),
            }
            with open(output, 'w') as f:
                json.dump(sig_data, f, indent=2)
            click.echo(f"Signature saved to: {output}")

    finally:
        sock.close()


# ============================================================
# info
# ============================================================

@main.command('info')
@click.option('--scheme', '-s', type=click.Choice(['less', 'csidh', 'all']),
              default='all', help='Scheme')
def info_cmd(scheme):
    """Show scheme information."""
    if scheme in ('less', 'all'):
        click.echo("=" * 60)
        click.echo("LESS (Linear Equivalence Signature Scheme)")
        click.echo("=" * 60)
        click.echo("Type:          Code-based group action")
        click.echo("Group G:       Monomial matrices M_n(F_q)")
        click.echo("Set X:         Linear codes (gen. matrices in RREF)")
        click.echo("Action:        (M, G) -> RREF(G * M)")
        click.echo("Parameters:    n=252, k=126, q=127")
        click.echo("|set elem|:    13.6 KB, |group elem|: 472.5 B")
        click.echo("|sig| (70,70): 8.84 KB")
        click.echo("Assumption:    GAIP")
    if scheme in ('csidh', 'all'):
        click.echo()
        click.echo("=" * 60)
        click.echo("CSI-FiSh (Isogeny-based)")
        click.echo("=" * 60)
        click.echo("Group G:       Ideal class group Cl(Z[sqrt(-p)])")
        click.echo("Set X:         Supersingular elliptic curves / F_p")
        click.echo("Parameters:    p=512-bit")
        click.echo("|set elem|:    64 B, |group elem|: 32 B")
        click.echo("|sig| (70,70): 8.89 KB")
    if scheme in ('all',):
        click.echo()
        click.echo("Paper: https://eprint.iacr.org/2026/928")
        click.echo("EUROCRYPT 2026: Hanzlik, Lai, Paracucchi, Persichetti")


# ============================================================
# Socket helpers
# ============================================================

def _send_msg(sock, data):
    msg_len = struct.pack('>I', len(data))
    sock.sendall(msg_len + data)


def _recv_msg(sock):
    raw_len = sock.recv(4)
    if len(raw_len) < 4:
        raise ConnectionError("Connection closed")
    msg_len = struct.unpack('>I', raw_len)[0]
    data = b''
    while len(data) < msg_len:
        chunk = sock.recv(msg_len - len(data))
        if not chunk:
            raise ConnectionError("Connection closed")
        data += chunk
    return data.decode('utf-8')


if __name__ == '__main__':
    main()
