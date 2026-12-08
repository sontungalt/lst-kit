"""One retry policy for model HTTP.

The rule follows langchain-ai/design-agent (Apache-2.0): retry connect failures,
408/409/429, and 5xx, up to five times, with a doubling jittered wait of about
15 seconds. Do not replay a response that already streamed tokens. There is no
provider SDK retry underneath this.
"""

import random

MAX_RETRIES = 5
# 0.5 + 1 + 2 + 4 + 8 = 15.5s before jitter. Jitter keeps each wait between half and all of that.
_RAW = (0.5, 1.0, 2.0, 4.0, 8.0)


def retry_delay(attempt: int, rng=None) -> float:
    """`attempt` is 1..5, the retry about to start."""
    raw = _RAW[min(max(attempt, 1), MAX_RETRIES) - 1]
    roll = (rng or random.random)()
    return raw * (0.5 + 0.5 * roll)


def retry_status(code: int) -> bool:
    if code in {408, 409, 429}:
        return True
    return code >= 500
