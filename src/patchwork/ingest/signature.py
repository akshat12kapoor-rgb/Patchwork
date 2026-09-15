import hashlib
import hmac


class SignatureError(Exception):
    """The request did not carry a signature this secret could have produced."""


def compute_signature(secret: str, body: bytes) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_signature(secret: str, body: bytes, header: str | None) -> None:
    """Raise SignatureError unless `header` is the SHA-256 HMAC of `body` under `secret`.

    Compared with compare_digest: a byte-by-byte `==` leaks the position of the first
    mismatch through timing, which is enough to forge a signature given patience.
    """
    if not header:
        raise SignatureError("missing X-Hub-Signature-256")
    if not header.startswith("sha256="):
        raise SignatureError("unsupported signature algorithm")
    expected = compute_signature(secret, body)
    if not hmac.compare_digest(expected, header):
        raise SignatureError("signature mismatch")
