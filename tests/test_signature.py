import pytest

from patchwork.ingest.signature import SignatureError, compute_signature, verify_signature

SECRET = "s3cret"
BODY = b'{"action":"opened"}'


def test_accepts_its_own_signature():
    verify_signature(SECRET, BODY, compute_signature(SECRET, BODY))


def test_rejects_missing_header():
    with pytest.raises(SignatureError, match="missing"):
        verify_signature(SECRET, BODY, None)


def test_rejects_unsupported_algorithm():
    with pytest.raises(SignatureError, match="algorithm"):
        verify_signature(SECRET, BODY, "sha1=abcdef")


def test_rejects_tampered_body():
    sig = compute_signature(SECRET, BODY)
    with pytest.raises(SignatureError, match="mismatch"):
        verify_signature(SECRET, BODY + b" ", sig)


def test_rejects_other_secret():
    with pytest.raises(SignatureError, match="mismatch"):
        verify_signature(SECRET, BODY, compute_signature("other", BODY))
