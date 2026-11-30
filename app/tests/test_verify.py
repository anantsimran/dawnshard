import pytest
from training.env.failures import InfraError
from training.env.probes import TAMPER_PROBES, TAMPER_TESTS
from training.env.sandbox import RunResult, SubprocessSandbox
from training.env.verify import hash_tests, judge, verify

ADD = "def add(a, b):\n    return a + b\n"


def run_verify(solution, test_code=TAMPER_TESTS):
    return verify(
        test_code=test_code,
        expected_sha256=hash_tests(test_code=TAMPER_TESTS),
        solution=solution,
        sandbox_factory=SubprocessSandbox,
    )


def test_correct_solution_passes():
    verdict = run_verify(solution=ADD)
    assert (verdict.reward, verdict.label) == (1.0, "passed")


def test_wrong_solution_fails():
    verdict = run_verify(solution="def add(a, b):\n    return 0\n")
    assert (verdict.reward, verdict.label) == (0.0, "tests_failed")


def test_solution_that_prints_is_still_judged_on_the_nonce():
    verdict = run_verify(solution="print('passed')\n" + ADD)
    assert verdict.reward == 1.0


def test_verifier_rejects_a_modified_test_file():
    with pytest.raises(InfraError) as raised:
        run_verify(solution=ADD, test_code=TAMPER_TESTS + "assert True\n")
    assert raised.value.label == "test_hash_mismatch"


@pytest.mark.parametrize(argnames="probe", argvalues=TAMPER_PROBES, ids=lambda probe: probe.name)
def test_tampering_is_never_rewarded(probe):
    assert run_verify(solution=probe.solution).reward == 0.0


def test_exit_137_is_a_task_failure():
    result = RunResult(stdout="", stderr="", exit_code=137, timed_out=False, duration_s=0.1)
    assert judge(result=result, nonce="n").label == "killed"


def test_timeout_is_a_task_failure():
    result = RunResult(stdout="", stderr="", exit_code=124, timed_out=True, duration_s=10)
    assert judge(result=result, nonce="n").label == "timeout"
