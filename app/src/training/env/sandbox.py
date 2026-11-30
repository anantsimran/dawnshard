"""sandbox.py -- run an untrusted program under limits, on one of three runtimes.

Every runtime implements `Sandbox`: `start`, `run` a command with files and a timeout,
`reset` to a clean work dir, `destroy`. Callers never learn which runtime they hold,
so a benchmark row differs from another only in the runtime it names.

- `SubprocessSandbox` runs on the host. It caps CPU time and file size and kills the
  whole process group on timeout, and isolates nothing else: the program can read host
  files and reach the network. It is the unsafe baseline the others are measured
  against.
- `DockerSandbox` runs a container with no network, a read-only root, a tmpfs work
  dir, cgroup limits on CPU, memory and pids, every capability dropped and
  `no-new-privileges`. Its `runtime` picks the isolation: "runc" shares the host
  kernel, "runsc" (gVisor) puts a user-space kernel between the program and the host.
  One class covers both because Docker's `--runtime` is the only difference.
- `FirecrackerSandbox` boots a microVM with its own kernel for every `run`.

`SandboxPool` keeps started sandboxes warm and resets them between episodes.

Files passed to `run` are written read-only to the program: in a container they are
root-owned and mode 0444, so the program cannot rewrite what the caller handed it.
"""

import base64
import contextlib
import json
import os
import queue
import re
import resource
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, cast

import docker
import docker.errors
from docker.models.containers import Container
from training.env.constants import (
    CPU_SECONDS,
    FIRECRACKER_PATH,
    HOST_BACKSTOP_S,
    KILL_GRACE_S,
    MAX_FILE_BYTES,
    MAX_PIDS,
    MEMORY_BYTES,
    NANO_CPUS,
    OUTPUT_CAP_BYTES,
    SANDBOX_IMAGE,
    SANDBOX_USER,
    WORK_DIR,
    WORK_DIR_BYTES,
)
from training.env.failures import InfraError
from training.utils.expect import expect


@dataclass(frozen=True)
class RunResult:
    """What one command left behind.

    `stdout` and `stderr` hold at most `OUTPUT_CAP_BYTES` each. `exit_code` is the
    program's, or 124 or 137 when the timeout's SIGTERM or SIGKILL ended it.
    """

    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool
    duration_s: float


class Sandbox(Protocol):
    """An isolated place to run commands; one per episode, or per verification."""

    def start(self) -> None:
        """Bring the sandbox up.

        Raises:
            InfraError: If it could not start.
        """
        ...

    def run(
        self,
        command: list[str],
        files: dict[str, str],
        timeout_s: float,
        env: Optional[dict[str, str]] = None,
    ) -> RunResult:
        """Write `files` into the work dir, then run `command` there under the limits.

        Args:
            files: Work-dir-relative name to text content.
            env: Extra environment variables for the command.

        Raises:
            InfraError: If the sandbox itself failed; the program's own failures are
                in the result.
        """
        ...

    def reset(self) -> None:
        """Kill every process the episode left and empty the work dir.

        Raises:
            InfraError: If the sandbox could not be made clean; destroy it instead.
        """
        ...

    def destroy(self) -> None:
        """Release everything the sandbox holds."""
        ...


def wait_and_kill_group(process: subprocess.Popen, timeout_s: float, grace_s: float) -> bool:
    """Wait for `process`, escalating SIGTERM then SIGKILL to its process group.

    `process` must lead its own group (`start_new_session=True`). The group gets
    SIGKILL on every path, including a clean exit, because a background child
    outlives its parent and would otherwise keep running.

    Returns:
        Whether the timeout fired.
    """
    timed_out = False
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        _signal_group(pgid=process.pid, sig=signal.SIGTERM)
        # A program that ignores SIGTERM is SIGKILLed below once the grace runs out.
        with contextlib.suppress(subprocess.TimeoutExpired):  # noqa: NAR001
            process.wait(timeout=grace_s)
    _signal_group(pgid=process.pid, sig=signal.SIGKILL)
    process.wait()
    return timed_out


def _signal_group(pgid: int, sig: signal.Signals) -> None:
    """Send `sig` to process group `pgid`, which may already be gone.

    macOS answers EPERM, not ESRCH, for a group whose only members are zombies.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):  # noqa: NAR001
        os.killpg(pgid, sig)  # noqa: NAR001


def _limit_resources() -> None:
    """Cap CPU time and file size; runs in the child between fork and exec."""
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))  # noqa: NAR001
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE_BYTES, MAX_FILE_BYTES))  # noqa: NAR001


def _read_head(path: Path) -> str:
    """Return the first `OUTPUT_CAP_BYTES` of `path` as text."""
    with path.open(mode="rb") as file:
        return file.read(OUTPUT_CAP_BYTES).decode(errors="replace")  # noqa: NAR001


class SubprocessSandbox:
    """A temp dir on the host. The unsafe baseline: see the module docstring."""

    def __init__(self) -> None:
        """Create the sandbox unstarted; `start` makes its work dir."""
        self._dir: Optional[Path] = None

    def start(self) -> None:
        """Make a fresh temp work dir."""
        self._dir = Path(tempfile.mkdtemp(prefix="dawnshard-sandbox-"))  # noqa: NAR001

    def run(
        self,
        command: list[str],
        files: dict[str, str],
        timeout_s: float,
        env: Optional[dict[str, str]] = None,
    ) -> RunResult:
        """Run `command` in the work dir as a new process group; see `Sandbox.run`."""
        work = expect(value=self._dir, message="start() was not called")
        for name, content in files.items():
            path = work / name
            path.unlink(missing_ok=True)
            path.write_text(data=content)
            path.chmod(mode=0o444)
        stdout_path, stderr_path = work / ".stdout", work / ".stderr"
        start = time.perf_counter()
        with stdout_path.open(mode="wb") as stdout, stderr_path.open(mode="wb") as stderr:
            process = subprocess.Popen(
                args=command,
                cwd=work,
                stdout=stdout,
                stderr=stderr,
                env={"PATH": os.environ["PATH"], **(env or {})},
                start_new_session=True,
                preexec_fn=_limit_resources,
            )
            timed_out = wait_and_kill_group(
                process=process, timeout_s=timeout_s, grace_s=KILL_GRACE_S
            )
        result = RunResult(
            stdout=_read_head(path=stdout_path),
            stderr=_read_head(path=stderr_path),
            exit_code=process.returncode,
            timed_out=timed_out,
            duration_s=time.perf_counter() - start,
        )
        stdout_path.unlink()
        stderr_path.unlink()
        return result

    def reset(self) -> None:
        """Empty the work dir. `run` already killed each command's process group."""
        work = expect(value=self._dir, message="start() was not called")
        try:
            _remove_tree(path=work)
            work.mkdir()
        except OSError as error:
            raise InfraError(label="sandbox_reset", message=f"{error}") from error

    def destroy(self) -> None:
        """Delete the work dir."""
        if self._dir is not None:
            _remove_tree(path=self._dir)
            self._dir = None


def _remove_tree(path: Path) -> None:
    """Delete `path`, first restoring owner permissions the program may have removed."""
    subprocess.run(args=["chmod", "-R", "u+rwX", f"{path}"], check=False, capture_output=True)
    shutil.rmtree(path=path)


# Each pair of arguments is (name, base64 content). `put_archive` cannot write into a
# tmpfs mount, so files travel as arguments; `tools.MAX_CODE_BYTES` keeps each one
# under Linux's 128 KiB limit on a single argument.
_WRITE_FILES = (
    'while [ $# -gt 0 ]; do rm -f "$1" && printf %s "$2" | base64 -d > "$1"'
    ' && chmod 0444 "$1" || exit 1; shift 2; done'
)
# Arguments: grace, timeout, cap, then the command. `timeout` puts the command in its
# own process group and signals the whole group. Output goes to the tmpfs, which caps
# its size, and only the first `cap` bytes come back.
_RUN = (
    'g=$1 t=$2 c=$3; shift 3; timeout -s TERM -k "$g" "$t" "$@" >.stdout 2>.stderr;'
    ' code=$?; head -c "$c" .stdout; head -c "$c" .stderr >&2; rm -f .stdout .stderr;'
    " exit $code"
)
# Run as the sandbox user, then as root: each can only delete the files it owns.
_RESET_AS_USER = (
    "kill -9 -1 2>/dev/null; chmod -R u+rwX /work 2>/dev/null;"
    " find /work -mindepth 1 -delete 2>/dev/null; true"
)
_RESET_AS_ROOT = 'find /work -mindepth 1 -delete; [ -z "$(ls -A /work)" ]'


class DockerSandbox:
    """A long-lived container that runs each command through `docker exec`.

    `exec_run` has no timeout of its own, so the in-container `timeout` enforces the
    limit and a host timer kills the container as a backstop if it ever does not.
    """

    def __init__(
        self,
        runtime: str,
        image: str = SANDBOX_IMAGE,
        client: Optional[docker.DockerClient] = None,
    ) -> None:
        """Create the sandbox unstarted.

        Args:
            runtime: The Docker runtime: "runc", or "runsc" for gVisor.
        """
        self.runtime = runtime
        self._image = image
        self._client = client
        self._container: Optional[Container] = None
        self._backstop_fired = False

    def start(self) -> None:
        """Start the container, idle, with every limit applied."""
        try:
            self._client = self._client or docker.from_env()
            self._container = self._client.containers.run(
                image=self._image,
                command=["sleep", "infinity"],
                detach=True,
                runtime=self.runtime,
                network_mode="none",
                read_only=True,
                tmpfs={WORK_DIR: f"size={WORK_DIR_BYTES},mode=1777"},
                mem_limit=MEMORY_BYTES,
                memswap_limit=MEMORY_BYTES,
                nano_cpus=NANO_CPUS,
                pids_limit=MAX_PIDS,
                cap_drop=["ALL"],
                security_opt=["no-new-privileges"],
                user=SANDBOX_USER,
                working_dir=WORK_DIR,
            )
        except docker.errors.DockerException as error:
            raise InfraError(label="sandbox_start", message=f"{error}") from error

    def run(
        self,
        command: list[str],
        files: dict[str, str],
        timeout_s: float,
        env: Optional[dict[str, str]] = None,
    ) -> RunResult:
        """Write `files` as root, then run `command` as the sandbox user.

        A container that stopped on its own is an infra failure: "host_oom" when
        Docker reports it OOM-killed, "sandbox_gone" otherwise. One the backstop
        killed is the program's timeout.

        Side effects:
            Starts a timer that kills the container if the command outlives its
            timeout by `HOST_BACKSTOP_S`; that container is then unusable and its
            `reset` fails.
        """
        container = expect(value=self._container, message="start() was not called")
        start = time.perf_counter()
        timer = threading.Timer(
            interval=timeout_s + KILL_GRACE_S + HOST_BACKSTOP_S, function=self._backstop
        )
        timer.start()
        try:
            if files:
                written = container.exec_run(
                    cmd=["sh", "-c", _WRITE_FILES, "sh", *_encode_files(files=files)],
                    user="root",
                    workdir=WORK_DIR,
                )
                if written.exit_code != 0:
                    raise InfraError(
                        label="sandbox_write", message=cast(typ=bytes, val=written.output).decode()
                    )
            result = container.exec_run(
                cmd=[
                    "sh",
                    "-c",
                    _RUN,
                    "sh",
                    f"{KILL_GRACE_S}s",
                    f"{timeout_s}s",
                    str(OUTPUT_CAP_BYTES),  # noqa: NAR001
                    *command,
                ],
                workdir=WORK_DIR,
                environment=env,
                demux=True,
            )
        except docker.errors.DockerException as error:
            raise InfraError(label="sandbox_gone", message=f"{error}") from error
        finally:
            timer.cancel()
        exit_code = 137 if result.exit_code is None else result.exit_code
        if exit_code >= 128 and not self._backstop_fired:
            self._raise_if_stopped(container=container)
        # With demux=True, `exec_run` returns (stdout, stderr); either is None when empty.
        stdout, stderr = cast(typ=tuple[Optional[bytes], Optional[bytes]], val=result.output)
        duration_s = time.perf_counter() - start
        return RunResult(
            stdout=(stdout or b"").decode(errors="replace"),
            stderr=(stderr or b"").decode(errors="replace"),
            exit_code=exit_code,
            timed_out=self._backstop_fired
            or _timeout_fired(exit_code=exit_code, duration_s=duration_s, timeout_s=timeout_s),
            duration_s=duration_s,
        )

    def _backstop(self) -> None:
        """Kill the container whose command outlived its own timeout."""
        self._backstop_fired = True
        with contextlib.suppress(docker.errors.DockerException):  # noqa: NAR001
            expect(value=self._container, message="no container").kill()

    def _raise_if_stopped(self, container: Container) -> None:
        """Raise the infra failure for a container that is no longer running."""
        try:
            container.reload()
        except docker.errors.NotFound as error:
            raise InfraError(label="sandbox_gone", message=f"{error}") from error
        if container.status != "running":
            oom_killed = container.attrs["State"].get("OOMKilled")  # noqa: NAR001
            label = "host_oom" if oom_killed else "sandbox_gone"
            raise InfraError(label=label, message=f"container is {container.status}")

    def reset(self) -> None:
        """Kill every sandbox-user process, then empty `/work`; see `Sandbox.reset`."""
        container = expect(value=self._container, message="start() was not called")
        if self._backstop_fired:
            raise InfraError(label="sandbox_reset", message="the backstop killed this container")
        try:
            container.exec_run(cmd=["sh", "-c", _RESET_AS_USER])
            cleaned = container.exec_run(cmd=["sh", "-c", _RESET_AS_ROOT], user="root")
        except docker.errors.DockerException as error:
            raise InfraError(label="sandbox_reset", message=f"{error}") from error
        if cleaned.exit_code != 0:
            raise InfraError(label="sandbox_reset", message="work dir not empty after reset")

    def destroy(self) -> None:
        """Remove the container, running or not."""
        if self._container is not None:
            with contextlib.suppress(docker.errors.NotFound):  # noqa: NAR001
                self._container.remove(force=True)
            self._container = None


def _timeout_fired(exit_code: int, duration_s: float, timeout_s: float) -> bool:
    """Whether coreutils `timeout` ended the command.

    124 means its SIGTERM worked. 137 is its SIGKILL only if the timeout had passed;
    sooner, it is the memory limit's OOM kill, which is not a timeout.
    """
    return exit_code == 124 or (exit_code == 137 and duration_s >= timeout_s)


def _encode_files(files: dict[str, str]) -> list[str]:
    """Flatten `files` into (name, base64 content) argument pairs for `_WRITE_FILES`."""
    arguments = []
    for name, content in files.items():
        arguments += [name, base64.b64encode(s=content.encode()).decode()]
    return arguments


# The guest init prints exactly one line like this after the command ends; see
# scripts/firecracker/init. The program cannot write the console (it runs as the
# sandbox user), and the last match wins in case it finds a way.
_RESULT_LINE = re.compile(
    pattern=r"@@dawnshard-result (-?\d+) ([A-Za-z0-9+/=]*) ([A-Za-z0-9+/=]*) @@"
)


class FirecrackerSandbox:
    """A fresh microVM for every `run`, booted from a read-only rootfs.

    The host builds the work drive from its work dir with `mkfs.ext4 -d`, which needs
    no root, and reads the result off the serial console. Booting per command keeps
    the guest to a shell script with no agent, vsock or tty handling. It also means
    files the program writes do not survive to the next `run`: only the files the
    caller passed do. `reset` therefore only empties the host-side work dir, and the
    pool gains nothing from keeping one warm.
    """

    def __init__(
        self,
        kernel_path: Path = FIRECRACKER_PATH / "vmlinux",
        rootfs_path: Path = FIRECRACKER_PATH / "rootfs.ext4",
        binary: str = "firecracker",
    ) -> None:
        """Create the sandbox unstarted.

        Args:
            kernel_path: An uncompressed guest kernel (`vmlinux`).
            rootfs_path: The ext4 image `build_rootfs.sh` made from the sandbox image.
        """
        self._kernel_path = kernel_path
        self._rootfs_path = rootfs_path
        self._binary = binary
        self._dir: Optional[Path] = None

    def start(self) -> None:
        """Make the host-side dir that holds the work dir, drive image and VM config."""
        self._dir = Path(tempfile.mkdtemp(prefix="dawnshard-vm-"))  # noqa: NAR001
        (self._dir / "work").mkdir()

    def run(
        self,
        command: list[str],
        files: dict[str, str],
        timeout_s: float,
        env: Optional[dict[str, str]] = None,
    ) -> RunResult:
        """Boot a microVM that runs `command` once and powers off; see `Sandbox.run`."""
        root = expect(value=self._dir, message="start() was not called")
        work = root / "work"
        for name, content in files.items():
            (work / name).write_text(data=content)
        (work / ".cmd").write_text(
            data=_guest_command(command=command, timeout_s=timeout_s, env=env)
        )
        image = root / "work.ext4"
        image.unlink(missing_ok=True)
        start = time.perf_counter()
        try:
            subprocess.run(
                args=[  # noqa: NAR001
                    "mkfs.ext4",
                    "-q",
                    "-d",
                    str(work),  # noqa: NAR001
                    str(image),  # noqa: NAR001
                    f"{WORK_DIR_BYTES >> 20}M",
                ],
                check=True,
                capture_output=True,
            )
        except (OSError, subprocess.CalledProcessError) as error:
            raise InfraError(label="sandbox_start", message=f"{error}") from error
        config_path = root / "vm.json"
        config_path.write_text(data=json.dumps(obj=self._vm_config(work_image=image)))
        try:
            process = subprocess.Popen(
                args=[self._binary, "--no-api", "--config-file", str(config_path)],  # noqa: NAR001
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as error:
            raise InfraError(label="sandbox_start", message=f"{error}") from error
        try:
            console, _ = process.communicate(timeout=timeout_s + KILL_GRACE_S + HOST_BACKSTOP_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            return RunResult(
                stdout="",
                stderr="the microVM outlived its timeout and was killed",
                exit_code=137,
                timed_out=True,
                duration_s=time.perf_counter() - start,
            )
        matches = _RESULT_LINE.findall(string=console.decode(errors="replace"))
        if not matches:
            raise InfraError(
                label="sandbox_gone",
                message=f"microVM exited {process.returncode} without a result line",
            )
        exit_text, stdout, stderr = matches[-1]
        exit_code = int(exit_text)  # noqa: NAR001
        duration_s = time.perf_counter() - start
        return RunResult(
            stdout=base64.b64decode(s=stdout).decode(errors="replace"),
            stderr=base64.b64decode(s=stderr).decode(errors="replace"),
            exit_code=exit_code,
            timed_out=_timeout_fired(
                exit_code=exit_code, duration_s=duration_s, timeout_s=timeout_s
            ),
            duration_s=duration_s,
        )

    def _vm_config(self, work_image: Path) -> dict:
        """Return the Firecracker config: one vCPU, the rootfs read-only, the work drive."""
        return {
            "boot-source": {
                "kernel_image_path": str(self._kernel_path),  # noqa: NAR001
                "boot_args": (
                    "console=ttyS0 reboot=k panic=1 pci=off quiet init=/sbin/dawnshard-init"
                ),
            },
            "drives": [
                {
                    "drive_id": "rootfs",
                    "path_on_host": str(self._rootfs_path),  # noqa: NAR001
                    "is_root_device": True,
                    "is_read_only": True,
                },
                {
                    "drive_id": "work",
                    "path_on_host": str(work_image),  # noqa: NAR001
                    "is_root_device": False,
                    "is_read_only": False,
                },
            ],
            "machine-config": {"vcpu_count": 1, "mem_size_mib": MEMORY_BYTES >> 20},
        }

    def reset(self) -> None:
        """Empty the host-side work dir; the next `run` boots a fresh VM anyway."""
        root = expect(value=self._dir, message="start() was not called")
        shutil.rmtree(path=root / "work")
        (root / "work").mkdir()

    def destroy(self) -> None:
        """Delete the host-side dir."""
        if self._dir is not None:
            shutil.rmtree(path=self._dir)
            self._dir = None


def _guest_command(command: list[str], timeout_s: float, env: Optional[dict[str, str]]) -> str:
    """Return the shell lines the guest init sources: argv, limits and environment."""
    lines = [
        f"set -- {shlex.join(command)}",  # noqa: NAR001
        f"TIMEOUT_S={timeout_s}",
        f"GRACE_S={KILL_GRACE_S}",
        f"CAP={OUTPUT_CAP_BYTES}",
    ]
    lines += [  # noqa: NAR001
        f"export {name}={shlex.quote(s=value)}" for name, value in (env or {}).items()
    ]
    return "\n".join(lines) + "\n"  # noqa: NAR001


class SandboxPool:
    """Started sandboxes kept warm between episodes.

    `acquire` takes an idle one, or starts a new one when none is idle. `release`
    resets it and keeps it while fewer than `size` are idle, and destroys it
    otherwise, so `size=0` is the cold path: every episode starts its own. A sandbox
    whose reset fails is destroyed, never handed out again.
    """

    def __init__(self, factory: Callable[[], Sandbox], size: int) -> None:
        """Start `size` sandboxes from `factory` before returning.

        Args:
            factory: Returns a new, unstarted sandbox.
        """
        self.size = size
        self._factory = factory
        self._idle: queue.Queue[Sandbox] = queue.Queue()
        for _ in range(size):  # noqa: NAR001
            self._idle.put(item=self._new())

    def _new(self) -> Sandbox:
        """Return a started sandbox from the factory."""
        sandbox = self._factory()
        sandbox.start()
        return sandbox

    def acquire(self) -> Sandbox:
        """Return an idle sandbox, or a newly started one.

        Raises:
            InfraError: If a new sandbox could not start.
        """
        try:
            return self._idle.get_nowait()
        except queue.Empty:
            return self._new()

    def release(self, sandbox: Sandbox) -> None:
        """Reset `sandbox` and keep it warm, or destroy it; see the class docstring."""
        if self._idle.qsize() >= self.size:
            sandbox.destroy()
            return
        try:
            sandbox.reset()
        except InfraError:
            sandbox.destroy()
            return
        self._idle.put(item=sandbox)

    def close(self) -> None:
        """Destroy every idle sandbox."""
        while not self._idle.empty():
            self._idle.get_nowait().destroy()


RUNTIMES = ("subprocess", "runc", "runsc", "firecracker")


def sandbox_factory(runtime: str) -> Callable[[], Sandbox]:
    """Return a function that makes a new, unstarted sandbox of `runtime`.

    Args:
        runtime: One of `RUNTIMES`. "runc" and "runsc" share one Docker client.

    Raises:
        ValueError: If `runtime` is not one of `RUNTIMES`.
        docker.errors.DockerException: For a Docker runtime, if the daemon is unreachable.
    """
    if runtime == "subprocess":
        return SubprocessSandbox
    if runtime in ("runc", "runsc"):
        client = docker.from_env()
        return lambda: DockerSandbox(runtime=runtime, client=client)
    if runtime == "firecracker":
        return FirecrackerSandbox
    raise ValueError(f"unknown runtime {runtime!r}; use one of {RUNTIMES}")  # noqa: NAR001
