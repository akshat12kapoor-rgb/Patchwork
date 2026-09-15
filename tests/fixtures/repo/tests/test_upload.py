from src.upload.retry import RetryPolicy


def test_backoff_is_capped():
    assert RetryPolicy(ceiling=4).backoff(10) == 4
