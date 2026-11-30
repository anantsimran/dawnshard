"""failures.py -- tell an infrastructure failure from a task failure.

A task failure is something the model's program did: tests that fail, a timeout, an
exit 137 from its own memory bomb. It is an observation or a verdict, never an
exception, and it is scored. An infra failure is something the harness did: a sandbox
that would not start or vanished, a model server that answered 503 or not at all. It
arrives as an exception, it is never scored, and the caller retries it under the same
episode id. Scoring it as 0 would teach the policy that correct answers were wrong.

Any other exception is a bug in the harness and is re-raised, not classified.
"""

import random
from typing import Optional

import openai


class InfraError(Exception):
    """A failure of the harness, not of the program under test.

    Attributes:
        label: The failure taxonomy's name for it, such as "sandbox_start".
    """

    def __init__(self, label: str, message: str) -> None:
        """Store the taxonomy label beside the message."""
        super().__init__(message)  # noqa: NAR001
        self.label = label


def classify_infra(error: BaseException) -> Optional[str]:
    """Return the infra failure's taxonomy label, or None when `error` is not one.

    `APITimeoutError` subclasses `APIConnectionError`, so a model call that times out
    is "model_unreachable".
    """
    if isinstance(error, InfraError):  # noqa: NAR001
        return error.label
    if isinstance(error, openai.APIStatusError) and error.status_code >= 500:  # noqa: NAR001
        return f"model_{error.status_code}"
    if isinstance(error, openai.APIConnectionError):  # noqa: NAR001
        return "model_unreachable"
    return None


def inject_fault(rate: float, rng: random.Random, where: str) -> None:
    """Raise an injected infra failure with probability `rate`.

    Args:
        where: The boundary it stands in for, "sandbox" or "model"; it becomes the
            label "injected_<where>".

    Raises:
        InfraError: With probability `rate`.
    """
    if rng.random() < rate:
        raise InfraError(label=f"injected_{where}", message=f"injected fault at {where}")
