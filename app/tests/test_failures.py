import random

import httpx2
import openai
import pytest
from training.env.failures import InfraError, classify_infra, inject_fault

REQUEST = httpx2.Request(method="POST", url="http://localhost:8000/v1/chat/completions")


@pytest.mark.parametrize(
    argnames=("error", "label"),
    argvalues=[
        (InfraError(label="host_oom", message="container OOM-killed"), "host_oom"),
        (InfraError(label="sandbox_start", message="no such runtime"), "sandbox_start"),
        (
            openai.InternalServerError(
                message="unavailable",
                response=httpx2.Response(status_code=503, request=REQUEST),
                body=None,
            ),
            "model_503",
        ),
        (openai.APIConnectionError(request=REQUEST), "model_unreachable"),
        (openai.APITimeoutError(request=REQUEST), "model_unreachable"),
    ],
)
def test_infra_failures_get_their_label(error, label):
    assert classify_infra(error=error) == label


def test_a_bad_request_is_not_infra():
    error = openai.BadRequestError(
        message="bad", response=httpx2.Response(status_code=400, request=REQUEST), body=None
    )
    assert classify_infra(error=error) is None


def test_a_harness_bug_is_not_infra():
    assert classify_infra(error=KeyError("task_id")) is None  # noqa: NAR001


def test_inject_fault_at_rate_one_always_raises():
    with pytest.raises(InfraError) as raised:
        inject_fault(rate=1.0, rng=random.Random(0), where="model")  # noqa: NAR001
    assert raised.value.label == "injected_model"


def test_inject_fault_at_rate_zero_never_raises():
    inject_fault(rate=0.0, rng=random.Random(0), where="sandbox")  # noqa: NAR001
