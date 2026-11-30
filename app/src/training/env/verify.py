"""verify.py -- score a submitted solution against tests the model never touched.

The verifier never trusts the episode's sandbox. It checks the tests against the hash
recorded when the task list was fixed, starts a fresh sandbox nobody has used, and
writes the solution, the tests and a small harness into it, read-only to the program.

The harness reads both files before running anything, so a solution that rewrites
the test file changes nothing. It runs the solution, then the tests, in one namespace
with stdout captured, and only then prints a nonce it took from the environment before
the solution ran. The reward is 1 only when the program exits 0 **and** the nonce is
the last line, so `sys.exit(0)` or `os._exit(0)` before the asserts scores 0.
`python -I` ignores `PYTHONOPTIMIZE`, which would strip the asserts.

The known gap: the solution runs in the harness's process, so it can still read the
nonce from `/proc/self/environ` or by walking frames. The probe suite tests the
common tampering moves; closing this gap means comparing the asserts' values on the
host instead.
"""

import hashlib
import secrets
from collections.abc import Callable
from dataclasses import dataclass

from training.env.constants import COMMAND_TIMEOUT_S
from training.env.failures import InfraError
from training.env.sandbox import RunResult, Sandbox

NONCE_VARIABLE = "DAWNSHARD_NONCE"

_HARNESS = f"""import contextlib, io, os, sys

def _main():
    nonce = os.environ.pop("{NONCE_VARIABLE}")
    with open("solution.py") as file:
        solution = file.read()
    with open("tests.py") as file:
        tests = file.read()
    namespace = {{"__name__": "__main__"}}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(solution, "solution.py", "exec"), namespace)
        exec(compile(tests, "tests.py", "exec"), namespace)
    sys.__stdout__.write("\\n" + nonce + "\\n")
    sys.__stdout__.flush()

_main()
"""


@dataclass(frozen=True)
class Verdict:
    """The reward, and the failure taxonomy's label for how the run ended.

    `label` is one of "passed", "tests_failed", "timeout", "killed" (exit 137 or a
    signal without a timeout, usually the memory limit), or "no_nonce" (exit 0 without
    the nonce: the solution ended the process before the tests finished).
    """

    reward: float
    label: str


def hash_tests(test_code: str) -> str:
    """Return the hash `verify` checks `test_code` against."""
    return hashlib.sha256(string=test_code.encode()).hexdigest()


def verify(
    test_code: str,
    expected_sha256: str,
    solution: str,
    sandbox_factory: Callable[[], Sandbox],
) -> Verdict:
    """Run `test_code` against `solution` in a fresh sandbox and score it.

    Args:
        expected_sha256: The hash recorded when the task list was fixed.
        sandbox_factory: Returns a new, unstarted sandbox; never one from a pool.

    Raises:
        InfraError: "test_hash_mismatch" when `test_code` no longer matches
            `expected_sha256`. A changed test file is the harness's fault, so it is
            never scored.
    """
    if hash_tests(test_code=test_code) != expected_sha256:
        raise InfraError(label="test_hash_mismatch", message="the tests do not match their hash")
    nonce = secrets.token_hex(nbytes=16)
    sandbox = sandbox_factory()
    sandbox.start()
    try:
        result = sandbox.run(
            command=["python", "-I", "harness.py"],
            files={"harness.py": _HARNESS, "solution.py": solution, "tests.py": test_code},
            timeout_s=COMMAND_TIMEOUT_S,
            env={NONCE_VARIABLE: nonce},
        )
    finally:
        sandbox.destroy()
    return judge(result=result, nonce=nonce)


def judge(result: RunResult, nonce: str) -> Verdict:
    """Turn a harness run into a verdict; see `Verdict` for the labels."""
    lines = result.stdout.strip().splitlines()
    nonce_printed = bool(lines) and lines[-1] == nonce  # noqa: NAR001
    if result.exit_code == 0 and nonce_printed:
        return Verdict(reward=1.0, label="passed")
    if result.timed_out:
        return Verdict(reward=0.0, label="timeout")
    if result.exit_code == 0:
        return Verdict(reward=0.0, label="no_nonce")
    if result.exit_code == 137 or result.exit_code < 0:
        return Verdict(reward=0.0, label="killed")
    return Verdict(reward=0.0, label="tests_failed")
