"""When a failed GitHub request may be sent again, and how long GitHub asks us to wait.

Pure functions of one response or error; the client owns the loop, the
backoff and the clock.
"""

import httpx

# Statuses that may be temporary, but may also mean GitHub already did the work
# (a 502 can arrive after the request was processed): retried for GET/PATCH only.
RETRYABLE_SERVER_ERRORS = (500, 502, 503, 504)

# Network errors raised before the request was sent, so retrying can't
# duplicate anything, even for POST.
NEVER_SENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


def is_secondary_rate_limit(response: httpx.Response) -> bool:
    if response.status_code not in (403, 429):
        return False
    return "secondary rate limit" in response.text.lower()


def is_rate_limited(response: httpx.Response) -> bool:
    """429, or a 403 that carries a rate-limit signal (a plain 403 = no permission)."""
    if response.status_code == 429:
        return True
    if response.status_code == 403:
        if "retry-after" in response.headers:
            return True
        if response.headers.get("x-ratelimit-remaining") == "0":
            return True
        if is_secondary_rate_limit(response):
            return True
    return False


def retry_delay(response: httpx.Response, now: float) -> float | None:
    """Return the header-requested delay in seconds, or None to fall back to backoff.

    `now` must be wall-clock Unix time (`time.time()`): `x-ratelimit-reset` is an
    epoch timestamp, not a duration.
    """
    retry_after = response.headers.get("retry-after")
    if retry_after is not None:
        try:
            return float(retry_after)
        except ValueError:
            return None

    if response.headers.get("x-ratelimit-remaining") == "0":
        reset_raw = response.headers.get("x-ratelimit-reset")
        if reset_raw is not None:
            try:
                return float(reset_raw) - now
            except ValueError:
                return None

    return None


def should_retry(method: str, *, response: httpx.Response | None = None, error: Exception | None = None) -> bool:
    """GET is always safe to repeat; POST only when it certainly had no effect.

    PATCH counts as safe here because ours sets the whole body: repeating it
    gives the same result (not true of every PATCH in general).
    """
    is_idempotent = method.upper() in ("GET", "PATCH")

    if error is not None:
        if isinstance(error, NEVER_SENT_ERRORS):
            return True
        if isinstance(error, httpx.RequestError):
            # ReadTimeout etc.: the request may have been processed.
            return is_idempotent
        return False

    if response is not None:
        if is_rate_limited(response):
            return True  # GitHub refused it before doing anything
        if response.status_code in RETRYABLE_SERVER_ERRORS:
            return is_idempotent
        return False

    return False
