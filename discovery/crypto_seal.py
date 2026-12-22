"""Pure-stdlib cryptography, RFC 8785 JCS canonical JSON, and 0x00/0x01 Merkle seals.

Implements RFC 8032 Ed25519 signing and verification using Python integer modular
arithmetic and hashlib.sha512 with zero third-party dependencies and zero subprocess
calls. Post-quantum metadata fields carry ML-DSA-65 reserved slots only; no ML-DSA
signing math is implemented here.

Merkle hashing uses 0x00 leaf / 0x01 internal SHA-256 domain separation with
odd-leaf duplication to match Meta-Vengine mlock/crypto.py (distinct from RFC 6962
Section 2.1 split-at-largest-power-of-two recursion). Adapted cleanly so
ResearchGravity carries zero cross-repository runtime import coupling.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import secrets
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

ED25519_ALG = "Ed25519"
PQC_RESERVED_ALG = "ML-DSA-65"
DEFAULT_ATTESTATION_LEVEL = "self_signed"
RECEIPT_SCHEMA_VERSION = "researchgravity.omega_discovery.v1"
SCOPE_NOTE = (
    "Cryptographic envelope and Merkle root attest deterministic execution of stated "
    "local scripts, canonical input digests, and Z3/SymPy/NumPy gate verdicts. They "
    "do not certify unexecuted physical experiments, external lab replication, or "
    "post-quantum ML-DSA-65 signatures (reserved metadata slot only)."
)

# RFC 8032 Section 5.1 Ed25519 curve parameters.
_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_D2 = (2 * _D) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)


def _recover_x(y: int, sign: int) -> int | None:
    if y >= _P or sign not in (0, 1):
        return None
    x2 = ((y * y - 1) * pow((_D * y * y + 1) % _P, _P - 2, _P)) % _P
    if x2 == 0:
        return 0 if sign == 0 else None
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = (x * _SQRT_M1) % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_BY = (4 * pow(5, _P - 2, _P)) % _P
_BX = _recover_x(_BY, 0)
if _BX is None:  # pragma: no cover - mathematical invariant
    raise RuntimeError("Failed to initialize Ed25519 base point")
_IDENTITY: tuple[int, int, int, int] = (0, 1, 1, 0)
_BASE_POINT: tuple[int, int, int, int] = (_BX, _BY, 1, (_BX * _BY) % _P)


def _point_add(
    p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (t1 * _D2 * t2) % _P
    d = (z1 * 2 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _point_mul(scalar: int, point: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    result = _IDENTITY
    addend = point
    k = scalar
    while k > 0:
        if k & 1:
            result = _point_add(result, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return result


def _point_equal(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> bool:
    x1, y1, z1, _ = p1
    x2, y2, z2, _ = p2
    return ((x1 * z2 - x2 * z1) % _P == 0) and ((y1 * z2 - y2 * z1) % _P == 0)


def _point_compress(point: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = point
    z_inv = pow(z, _P - 2, _P)
    ax = (x * z_inv) % _P
    ay = (y * z_inv) % _P
    return (ay | ((ax & 1) << 255)).to_bytes(32, "little")


def _point_decompress(data: bytes) -> tuple[int, int, int, int] | None:
    if len(data) != 32:
        return None
    val = int.from_bytes(data, "little")
    sign = val >> 255
    y = val & ((1 << 255) - 1)
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _P)


def _clamp_scalar(digest_prefix: bytes) -> int:
    scalar = int.from_bytes(digest_prefix, "little")
    scalar &= (1 << 254) - 8
    scalar |= 1 << 254
    return scalar


def b64_encode(data: bytes) -> str:
    """Encode raw bytes to a standard ASCII base64 string."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("Expected bytes-like object")
    return base64.b64encode(bytes(data)).decode("ascii")


def b64_decode(data: str) -> bytes:
    """Strictly decode a standard base64 ASCII string to bytes."""
    if not isinstance(data, str):
        raise TypeError("Expected base64 string")
    return base64.b64decode(data.encode("ascii"), validate=True)


def _format_float_jcs(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite float is forbidden in canonical JSON: {value!r}")
    if value == 0.0:
        return "0"
    dec = Decimal(repr(value))
    abs_val = abs(value)
    if 1e-6 <= abs_val < 1e21:
        text = format(dec.normalize(), "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text or "0"
    exp_text = format(dec.normalize(), "E")
    mantissa, exp_part = exp_text.split("E")
    if "." in mantissa:
        mantissa = mantissa.rstrip("0").rstrip(".")
    exp_num = int(exp_part)
    sign = "+" if exp_num >= 0 else "-"
    return f"{mantissa}e{sign}{abs(exp_num)}"


def _encode_jcs(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _format_float_jcs(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_encode_jcs(item) for item in value) + "]"
    if isinstance(value, Mapping):
        items: list[tuple[str, Any]] = []
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"Canonical JSON object keys must be strings, got {type(k).__name__}")
            items.append((k, v))
        items.sort(key=lambda kv: kv[0].encode("utf-16-be"))
        encoded_pairs = [
            json.dumps(k, ensure_ascii=False) + ":" + _encode_jcs(v) for k, v in items
        ]
        return "{" + ",".join(encoded_pairs) + "}"
    raise TypeError(f"Unsupported type for canonical JSON: {type(value).__name__}")


def canonicalize_jcs(obj: Any) -> str:
    """Serialize an object into RFC 8785-aligned compact JSON.

    Keys are sorted by UTF-16 code units, insignificant whitespace is omitted,
    and NaN or Infinity floats raise ValueError.
    """
    return _encode_jcs(obj)


def sha256_bytes(data: bytes) -> str:
    """Return lowercase SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_canonical(obj: Any) -> str:
    """Return lowercase SHA-256 hex digest of canonicalized UTF-8 JSON bytes."""
    return sha256_bytes(canonicalize_jcs(obj).encode("utf-8"))


def generate_ed25519_keypair() -> tuple[bytes, bytes]:
    """Generate a fresh CSPRNG Ed25519 (seed32, pub32) keypair."""
    seed32 = secrets.token_bytes(32)
    return seed32, ed25519_public_from_seed(seed32)


def ed25519_public_from_seed(seed32: bytes) -> bytes:
    """Derive the 32-byte RFC 8032 Ed25519 public key from a 32-byte seed."""
    if not isinstance(seed32, (bytes, bytearray)) or len(seed32) != 32:
        raise ValueError("Ed25519 seed must be exactly 32 bytes")
    digest = hashlib.sha512(bytes(seed32)).digest()
    scalar = _clamp_scalar(digest[:32])
    return _point_compress(_point_mul(scalar, _BASE_POINT))


def ed25519_sign(seed32: bytes, msg_bytes: bytes) -> bytes:
    """Sign msg_bytes with a 32-byte RFC 8032 Ed25519 seed, returning 64-byte signature."""
    if not isinstance(seed32, (bytes, bytearray)) or len(seed32) != 32:
        raise ValueError("Ed25519 seed must be exactly 32 bytes")
    if not isinstance(msg_bytes, (bytes, bytearray)):
        raise TypeError("Message must be bytes-like")
    msg = bytes(msg_bytes)
    digest = hashlib.sha512(bytes(seed32)).digest()
    scalar = _clamp_scalar(digest[:32])
    prefix = digest[32:]
    pub32 = _point_compress(_point_mul(scalar, _BASE_POINT))

    r_digest = hashlib.sha512(prefix + msg).digest()
    r_scalar = int.from_bytes(r_digest, "little") % _L
    r_bytes = _point_compress(_point_mul(r_scalar, _BASE_POINT))

    k_digest = hashlib.sha512(r_bytes + pub32 + msg).digest()
    k_scalar = int.from_bytes(k_digest, "little") % _L
    s_scalar = (r_scalar + k_scalar * scalar) % _L
    return r_bytes + s_scalar.to_bytes(32, "little")


def ed25519_verify(pub32: bytes, msg_bytes: bytes, sig64: bytes) -> bool:
    """Verify a 64-byte RFC 8032 Ed25519 signature against pub32 and msg_bytes."""
    if (
        not isinstance(pub32, (bytes, bytearray))
        or not isinstance(sig64, (bytes, bytearray))
        or not isinstance(msg_bytes, (bytes, bytearray))
    ):
        return False
    pub = bytes(pub32)
    sig = bytes(sig64)
    msg = bytes(msg_bytes)
    if len(pub) != 32 or len(sig) != 64:
        return False

    r_bytes = sig[:32]
    s_scalar = int.from_bytes(sig[32:], "little")
    if s_scalar >= _L:
        return False

    pub_point = _point_decompress(pub)
    r_point = _point_decompress(r_bytes)
    if pub_point is None or r_point is None:
        return False

    k_digest = hashlib.sha512(r_bytes + pub + msg).digest()
    k_scalar = int.from_bytes(k_digest, "little") % _L

    lhs = _point_mul(s_scalar, _BASE_POINT)
    rhs = _point_add(r_point, _point_mul(k_scalar, pub_point))
    return _point_equal(lhs, rhs)


def _strip_envelope(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in payload.items() if k != "crypto_envelope"}


def _parse_hex_digest(hex_digest: str) -> bytes:
    if not isinstance(hex_digest, str) or len(hex_digest) != 64:
        raise ValueError(f"Expected 64-character SHA-256 hex digest, got {hex_digest!r}")
    return bytes.fromhex(hex_digest)


def merkle_root(hex_digests: Sequence[str]) -> str:
    """Compute a 0x00/0x01 domain-separated SHA-256 Merkle root with odd-leaf duplication."""
    if not hex_digests:
        return hashlib.sha256(b"").hexdigest()
    level = [hashlib.sha256(b"\x00" + _parse_hex_digest(d)).digest() for d in hex_digests]
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level: list[bytes] = []
        for idx in range(0, len(level), 2):
            next_level.append(hashlib.sha256(b"\x01" + level[idx] + level[idx + 1]).digest())
        level = next_level
    return level[0].hex()


def build_crypto_envelope(
    payload: Mapping[str, Any],
    seed32: bytes,
    key_id: str,
    *,
    attestation_level: str = DEFAULT_ATTESTATION_LEVEL,
) -> dict[str, Any]:
    """Build a signed Ed25519 crypto_envelope with reserved ML-DSA-65 metadata slots."""
    unsigned = _strip_envelope(payload)
    canonical_bytes = canonicalize_jcs(unsigned).encode("utf-8")
    pub32 = ed25519_public_from_seed(seed32)
    sig64 = ed25519_sign(seed32, canonical_bytes)
    return {
        "alg": ED25519_ALG,
        "key_id": key_id,
        "public_key_b64": b64_encode(pub32),
        "payload_sha256": sha256_bytes(canonical_bytes),
        "signature_b64": b64_encode(sig64),
        "pqc_reserved_alg": PQC_RESERVED_ALG,
        "pqc_pub_key_ref": None,
        "pqc_sig": None,
        "attestation_level": attestation_level,
    }


def verify_crypto_envelope(
    payload: Mapping[str, Any],
    envelope: Mapping[str, Any],
    pub_b64: str,
) -> bool:
    """Verify payload digest and Ed25519 signature in crypto_envelope against pinned pub_b64."""
    if not isinstance(payload, Mapping) or not isinstance(envelope, Mapping):
        return False
    if envelope.get("alg") != ED25519_ALG:
        return False
    if envelope.get("pqc_reserved_alg") != PQC_RESERVED_ALG:
        return False
    if envelope.get("pqc_sig") is not None:
        return False
    env_pub = envelope.get("public_key_b64")
    if not isinstance(pub_b64, str) or not isinstance(env_pub, str):
        return False
    if env_pub != pub_b64:
        return False
    sig_b64 = envelope.get("signature_b64")
    claimed_sha = envelope.get("payload_sha256")
    if not isinstance(sig_b64, str) or not isinstance(claimed_sha, str):
        return False

    try:
        unsigned = _strip_envelope(payload)
        canonical_bytes = canonicalize_jcs(unsigned).encode("utf-8")
        actual_sha = sha256_bytes(canonical_bytes)
        if actual_sha != claimed_sha:
            return False
        pub32 = b64_decode(pub_b64)
        sig64 = b64_decode(sig_b64)
    except (TypeError, ValueError):
        return False

    return ed25519_verify(pub32, canonical_bytes, sig64)


def compute_merkle_leaves(payload: Mapping[str, Any]) -> list[str]:
    """Compute sorted leaf SHA-256 digests over top-level unsigned payload sections."""
    unsigned = _strip_envelope(payload)
    leaves: list[str] = []
    for key in sorted(k for k in unsigned if k not in ("merkle_root", "merkle_leaves")):
        leaves.append(sha256_canonical({key: unsigned[key]}))
    return leaves


def seal_receipt(
    payload: Mapping[str, Any],
    *,
    seed32: bytes | None = None,
    key_id: str | None = None,
    attestation_level: str = DEFAULT_ATTESTATION_LEVEL,
) -> dict[str, Any]:
    """Attach Merkle leaves, RFC 6962 Merkle root, and Ed25519 crypto_envelope."""
    sealed: dict[str, Any] = dict(_strip_envelope(payload))
    leaves = compute_merkle_leaves(sealed)
    sealed["merkle_leaves"] = leaves
    sealed["merkle_root"] = merkle_root(leaves)
    if seed32 is None:
        seed32, pub32 = generate_ed25519_keypair()
    else:
        pub32 = ed25519_public_from_seed(seed32)
    resolved_key_id = key_id or f"ed25519:{sha256_bytes(pub32)[:16]}"
    sealed["crypto_envelope"] = build_crypto_envelope(
        sealed,
        seed32,
        resolved_key_id,
        attestation_level=attestation_level,
    )
    return sealed


def verify_receipt(
    receipt: Mapping[str, Any],
    *,
    pinned_pub_b64: str | None = None,
) -> tuple[bool, list[str]]:
    """Offline verification of RFC 8785 JCS, RFC 6962 Merkle root, and Ed25519 signature.

    Returns (is_valid, reasons). When is_valid is True, reasons is empty.
    """
    reasons: list[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["receipt is not a JSON object"]

    envelope = receipt.get("crypto_envelope")
    if not isinstance(envelope, Mapping):
        return False, ["missing or invalid crypto_envelope"]

    pub_b64 = pinned_pub_b64 if pinned_pub_b64 is not None else envelope.get("public_key_b64")
    if not isinstance(pub_b64, str) or not pub_b64:
        return False, ["missing public_key_b64"]

    if "merkle_leaves" in receipt or "merkle_root" in receipt:
        claimed_leaves = receipt.get("merkle_leaves")
        claimed_root = receipt.get("merkle_root")
        if not isinstance(claimed_leaves, list) or not isinstance(claimed_root, str):
            reasons.append("invalid merkle_leaves or merkle_root type")
        else:
            try:
                expected_leaves = compute_merkle_leaves(receipt)
                if claimed_leaves != expected_leaves:
                    reasons.append("merkle_leaves mismatch against canonical payload sections")
                recomputed_root = merkle_root(claimed_leaves)
                if recomputed_root != claimed_root:
                    reasons.append("merkle_root mismatch against merkle_leaves")
            except (TypeError, ValueError) as exc:
                reasons.append(f"merkle recomputation failed: {exc}")

    if not verify_crypto_envelope(receipt, envelope, pub_b64):
        reasons.append("crypto_envelope digest or Ed25519 signature verification failed")

    return (len(reasons) == 0), reasons


def verify_receipt_file(
    path: str | Path,
    *,
    pinned_pub_b64: str | None = None,
) -> tuple[bool, list[str]]:
    """Read a JSON receipt from disk and verify Merkle root + JCS + Ed25519 offline."""
    receipt_path = Path(path)
    if not receipt_path.is_file():
        return False, [f"receipt file not found: {receipt_path}"]
    try:
        raw_text = receipt_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, [f"failed to parse receipt JSON: {exc}"]
    return verify_receipt(data, pinned_pub_b64=pinned_pub_b64)
