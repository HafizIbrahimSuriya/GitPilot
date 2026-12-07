"""Safe storage for API keys.

Two different jobs, two different tools:

  * HASH     - SHA-256 of the key. One-way, so it can never give the key back. We keep it only as a *fingerprint*
               ("is this the same key I saved?", "did the saved key get damaged?"), and show a short piece of it.
  * ENCRYPT  - the key must come back when you pick a provider (so GitPilot can connect for you), so it is stored
               encrypted, never as plain text.

Only the Python standard library is used (GitPilot has to work before any package is installed).

How the encryption works (kept simple on purpose):
  1. A random 32-byte secret is made once and saved in  ~/.gitpilot/vault.key  (owner-only permissions).
  2. For every key we pick a fresh random "nonce" and make a keystream with HMAC-SHA256(secret, nonce + counter).
  3. The key is XOR-ed with that keystream, then an HMAC tag is added so tampering is detected when decrypting.

What this protects: someone who opens config.json / providers.json (a backup, a screen share, an accidental git add)
sees no readable key. What it does NOT protect: someone who can read your whole ~/.gitpilot folder AND vault.key
(for example, they are logged in as you). That is the same limit every local password store has without a master password.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
from pathlib import Path


PREFIX = "gp1:"          # marks a value that GitPilot encrypted (so we can tell it from an old plain-text key)
NONCE_LEN = 16
TAG_LEN = 32


class VaultError(Exception):
    pass


def _key_file() -> Path:
    from . import config      # imported here because config.py also uses this module (avoids a circular import)
    return config.HOME / "vault.key"


def _secret() -> bytes:
    """The machine secret. Created on first use, then re-read every time."""
    path = _key_file()
    try:
        data = path.read_bytes()
        if len(data) == 32:
            return data
    except OSError:
        pass
    data = secrets.token_bytes(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return data


def _keystream(secret: bytes, nonce: bytes, length: int) -> bytes:
    out = b""
    counter = 0
    while len(out) < length:
        out += hmac.new(secret, nonce + counter.to_bytes(4, "big"), hashlib.sha256).digest()
        counter += 1
    return out[:length]


def encrypt(plain: str) -> str:
    """Plain text -> 'gp1:...' (safe to write to disk). An empty string stays empty."""
    if not plain:
        return ""
    secret = _secret()
    nonce = secrets.token_bytes(NONCE_LEN)
    raw = plain.encode("utf-8")
    body = bytes(a ^ b for a, b in zip(raw, _keystream(secret, nonce, len(raw))))
    tag = hmac.new(secret, nonce + body, hashlib.sha256).digest()
    return PREFIX + base64.urlsafe_b64encode(nonce + body + tag).decode("ascii")


def decrypt(token: str) -> str:
    """'gp1:...' -> plain text. A value without the prefix is an old plain-text key and is returned as it is."""
    if not token:
        return ""
    if not token.startswith(PREFIX):
        return token
    try:
        blob = base64.urlsafe_b64decode(token[len(PREFIX):].encode("ascii"))
    except Exception as e:
        raise VaultError("the saved key is damaged") from e
    if len(blob) < NONCE_LEN + TAG_LEN:
        raise VaultError("the saved key is damaged")
    nonce, body, tag = blob[:NONCE_LEN], blob[NONCE_LEN:-TAG_LEN], blob[-TAG_LEN:]
    secret = _secret()
    expected = hmac.new(secret, nonce + body, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise VaultError("the saved key cannot be opened (vault.key changed, or the file was edited)")
    return bytes(a ^ b for a, b in zip(body, _keystream(secret, nonce, len(body)))).decode("utf-8")


def fingerprint(plain: str) -> str:
    """SHA-256 of the key, as hex. '' when there is no key."""
    return hashlib.sha256(plain.encode("utf-8")).hexdigest() if plain else ""


def short_fingerprint(plain_or_hash: str, is_hash: bool = False) -> str:
    """First 12 characters of the hash - enough to recognise a key, useless to guess one."""
    h = plain_or_hash if is_hash else fingerprint(plain_or_hash)
    return h[:12]


def matches(plain: str, saved_hash: str) -> bool:
    """Does this key have the same hash as the one we saved?"""
    return bool(saved_hash) and hmac.compare_digest(fingerprint(plain), saved_hash)
