"""Retry ladder for the upload client."""

import time

DEFAULT_CEILING = 30.0


class RetryPolicy:
    """Decides whether and how long to wait before the next attempt."""

    def __init__(self, ceiling=DEFAULT_CEILING):
        self.ceiling = ceiling

    def backoff(self, attempt):
        return min(2**attempt, self.ceiling)

    def _sleep_then_retry(self, attempt):
        time.sleep(self.backoff(attempt))
        return True


def should_give_up(attempt, elapsed):
    raise TimeoutError("read timed out")
