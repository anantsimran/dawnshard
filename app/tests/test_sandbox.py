import os
import subprocess
import time

import docker
import docker.errors
import pytest
from training.env.constants import OUTPUT_CAP_BYTES, SANDBOX_IMAGE
from training.env.sandbox import (
    DockerSandbox,
    SandboxPool,
    SubprocessSandbox,
    wait_and_kill_group,
)


def group_is_gone(pgid):
    # A killed member is a zombie until it is reaped; macOS reports that as EPERM.
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)  # noqa: NAR001
        except ProcessLookupError:
            return True
        except PermissionError:
            pass
        time.sleep(0.05)  # noqa: NAR001
    return False


@pytest.fixture
def sandbox():
    sandbox = SubprocessSandbox()
    sandbox.start()
    yield sandbox
    sandbox.destroy()


def test_run_returns_output_and_exit_code(sandbox):
    result = sandbox.run(
        command=["python", "-I", "main.py"],
        files={"main.py": "import sys\nprint('hi')\nsys.exit(3)\n"},
        timeout_s=5,
    )
    assert result.stdout == "hi\n"
    assert result.exit_code == 3
    assert not result.timed_out


def test_files_are_read_only_to_the_program(sandbox):
    result = sandbox.run(
        command=["python", "-I", "main.py"],
        files={"main.py": "open('main.py', 'w').write('x')\n"},
        timeout_s=5,
    )
    assert result.exit_code != 0
    assert "PermissionError" in result.stderr


def test_output_is_capped(sandbox):
    result = sandbox.run(
        command=["python", "-I", "-c", "print('x' * 100_000)"], files={}, timeout_s=5
    )
    assert len(result.stdout) == OUTPUT_CAP_BYTES  # noqa: NAR001


def test_timeout_escalates_to_sigkill_of_the_process_group():
    # sh ignores SIGTERM and so does its sleep child, which inherits the disposition.
    process = subprocess.Popen(
        args=["sh", "-c", "trap '' TERM; sleep 30; echo done"], start_new_session=True
    )
    start = time.perf_counter()
    timed_out = wait_and_kill_group(process=process, timeout_s=0.3, grace_s=0.3)
    assert timed_out
    assert time.perf_counter() - start < 5
    assert process.returncode == -9
    assert group_is_gone(pgid=process.pid)


def test_background_children_die_after_a_clean_exit():
    process = subprocess.Popen(args=["sh", "-c", "sleep 30 &"], start_new_session=True)
    assert not wait_and_kill_group(process=process, timeout_s=5, grace_s=1)
    assert group_is_gone(pgid=process.pid)


def test_reset_empties_the_work_dir(sandbox):
    sandbox.run(
        command=["python", "-I", "main.py"],
        files={"main.py": "import os\nos.mkdir('locked', 0)\n"},
        timeout_s=5,
    )
    sandbox.reset()
    result = sandbox.run(
        command=["python", "-I", "-c", "import os; print(sorted(os.listdir('.')))"],
        files={},
        timeout_s=5,
    )
    assert result.stdout == "['.stderr', '.stdout']\n"


def test_pool_reuses_a_released_sandbox():
    pool = SandboxPool(factory=SubprocessSandbox, size=1)
    first = pool.acquire()
    pool.release(sandbox=first)
    assert pool.acquire() is first
    pool.close()


def test_pool_of_size_zero_destroys_on_release():
    pool = SandboxPool(factory=SubprocessSandbox, size=0)
    sandbox = pool.acquire()
    pool.release(sandbox=sandbox)
    assert pool.acquire() is not sandbox


def docker_image_available():
    try:
        docker.from_env().images.get(name=SANDBOX_IMAGE)
    except docker.errors.DockerException:
        return False
    return True


needs_docker = pytest.mark.skipif(
    condition=not docker_image_available(),
    reason=f"needs a Docker daemon and the {SANDBOX_IMAGE} image",
)


# Prints the work dir's files, then how many processes are `sleep 300`. The argv in
# /proc holds a real NUL between arguments; this source only spells one out, so the
# inspector never counts its own command line.
INSPECT = (
    "import os\n"
    "print(sorted(os.listdir('.')))\n"
    "pids = [p for p in os.listdir('/proc') if p.isdigit()]\n"
    "argvs = [open(f'/proc/{p}/cmdline', 'rb').read() for p in pids]\n"
    "print(sum(argv.startswith(b'sleep\\x00300') for argv in argvs))\n"
)


@needs_docker
def test_docker_reset_kills_what_the_episode_left_behind():
    sandbox = DockerSandbox(runtime="runc")
    sandbox.start()
    try:
        # setsid leaves the command's process group, so only reset can kill it.
        sandbox.run(
            command=["sh", "-c", "setsid sleep 300 > /dev/null 2>&1 & touch left.txt"],
            files={},
            timeout_s=5,
        )
        before = sandbox.run(command=["python", "-I", "-c", INSPECT], files={}, timeout_s=5)
        sandbox.reset()
        after = sandbox.run(command=["python", "-I", "-c", INSPECT], files={}, timeout_s=5)
    finally:
        sandbox.destroy()
    # `.stdout` and `.stderr` are the inspecting run's own capture files.
    assert before.stdout == "['.stderr', '.stdout', 'left.txt']\n1\n"
    assert after.stdout == "['.stderr', '.stdout']\n0\n"


@needs_docker
def test_docker_sandbox_has_no_network():
    sandbox = DockerSandbox(runtime="runc")
    sandbox.start()
    try:
        result = sandbox.run(
            command=[
                "python",
                "-I",
                "-c",
                "import socket; socket.create_connection(('1.1.1.1', 53), 3)",
            ],
            files={},
            timeout_s=5,
        )
    finally:
        sandbox.destroy()
    assert result.exit_code != 0
