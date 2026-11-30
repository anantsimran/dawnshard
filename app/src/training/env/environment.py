"""environment.py -- a Gymnasium environment where an agent writes and submits code.

`CodeEnv.reset(seed=..., options={"task_id": ..., "episode_id": ...})` takes a sandbox
from the pool and returns the task's prompt. `step(action)` takes one tool call as
the model emitted it, `{"name": ..., "arguments": <JSON string>}`, and returns
Gymnasium's five-tuple: `terminated` when the agent submits, `truncated` when it runs
out of turns. `run_python` runs in the episode's sandbox. `submit` goes to the
verifier, which uses a fresh sandbox of its own.

Everything an episode did is in `EpisodeState`, which is plain JSON. Replaying its
`actions` through `replay_episode` re-executes the episode without the model, which is
how a saved reward is checked and how an infra failure is retried.
"""

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import gymnasium
from loguru import logger
from training.env.constants import COMMAND_TIMEOUT_S, MAX_TURNS
from training.env.failures import classify_infra
from training.env.sandbox import RunResult, Sandbox, SandboxPool
from training.env.tools import ToolError, parse_tool_call
from training.env.verify import verify
from training.utils.expect import expect


@dataclass(frozen=True)
class Task:
    """One problem: what the agent reads, and what the verifier runs.

    `test_sha256` is recorded when the task list is fixed, not computed from
    `test_code` at run time, so a changed test file is caught.
    """

    task_id: str
    prompt: str
    test_code: str
    test_sha256: str


@dataclass
class EpisodeState:
    """Everything one episode did, as plain JSON.

    Attributes:
        messages: The chat transcript; the agent loop appends to it.
        actions: Every tool call passed to `step`, in order. `replay_episode`
            re-executes these.
        observations: What `step` returned for each action.
        label: How the episode ended: a `Verdict` label, or "no_submit".
        tokens: Model tokens spent; the agent loop adds to it.
        acquire_s: Seconds `reset` waited for a sandbox.
        step_s: Seconds each `step` took, verification included.
        infra_failures: The taxonomy label of each infra failure this episode id hit,
            across retries.
        dropped: True when the retry failed too, so the episode was never scored.
    """

    episode_id: str
    task_id: str
    seed: int
    messages: list[dict] = field(default_factory=list)
    actions: list[dict[str, str]] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)
    reward: float = 0.0
    label: str = "no_submit"
    tokens: int = 0
    acquire_s: float = 0.0
    step_s: list[float] = field(default_factory=list)
    infra_failures: list[str] = field(default_factory=list)
    dropped: bool = False

    def to_json(self) -> str:
        """Serialize every field to one JSON line."""
        return json.dumps(obj=asdict(obj=self))

    @staticmethod
    def from_json(text: str) -> "EpisodeState":
        """Rebuild the state `to_json` wrote."""
        return EpisodeState(**json.loads(s=text))


def format_run(result: RunResult) -> str:
    """Render a `run_python` result as the observation the model reads."""
    status = "timed out" if result.timed_out else f"exit code {result.exit_code}"
    return f"{status}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"


class CodeEnv(gymnasium.Env):
    """Write, run and submit code for one task per episode; see the module docstring."""

    def __init__(
        self,
        tasks: dict[str, Task],
        pool: SandboxPool,
        verifier_factory: Callable[[], Sandbox],
        max_turns: int = MAX_TURNS,
    ) -> None:
        """Create the environment; no sandbox is held until `reset`.

        Args:
            tasks: Every task an episode may name, by `task_id`.
            pool: Where episode sandboxes come from and go back to.
            verifier_factory: Returns a new, unstarted sandbox for each `submit`.
        """
        self._tasks = tasks
        self._pool = pool
        self._verifier_factory = verifier_factory
        self._max_turns = max_turns
        self._sandbox: Optional[Sandbox] = None
        self.state: Optional[EpisodeState] = None

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None
    ) -> tuple[str, dict[str, Any]]:
        """Start an episode and return the task's prompt.

        Args:
            options: Must hold "task_id" and "episode_id". A retry passes the same
                "episode_id" so the episode is counted once.

        Raises:
            InfraError: If no sandbox could be acquired.

        Side effects:
            Releases the previous episode's sandbox, if it still holds one, and
            replaces `state`.
        """
        super().reset(seed=seed)
        options = expect(value=options, message='reset needs options with "task_id"')
        task = self._tasks[options["task_id"]]
        self.close()
        start = time.perf_counter()
        self._sandbox = self._pool.acquire()
        self.state = EpisodeState(
            episode_id=options["episode_id"],
            task_id=task.task_id,
            seed=seed or 0,
            acquire_s=time.perf_counter() - start,
        )
        return task.prompt, {"episode_id": self.state.episode_id}

    def step(self, action: dict[str, str]) -> tuple[str, float, bool, bool, dict[str, Any]]:
        """Execute one tool call and return `(observation, reward, terminated, truncated, info)`.

        A malformed call is an error observation, not an exception.

        Raises:
            InfraError: If a sandbox failed; the program's own failures are observations.

        Side effects:
            Appends to `state`, sets its `reward` and `label` on `submit`, and releases
            the sandbox when the episode ends.
        """
        state = expect(value=self.state, message="call reset before step")
        sandbox = expect(value=self._sandbox, message="the episode is over; call reset")
        state.actions.append(action)  # noqa: NAR001
        start = time.perf_counter()
        call = parse_tool_call(name=action["name"], arguments=action["arguments"])
        reward, terminated = 0.0, False
        if isinstance(call, ToolError):  # noqa: NAR001
            observation = f"error: {call.message}"
        elif call.name == "run_python":
            result = sandbox.run(
                command=["python", "-I", "main.py"],
                files={"main.py": call.code},
                timeout_s=COMMAND_TIMEOUT_S,
            )
            observation = format_run(result=result)
        else:
            task = self._tasks[state.task_id]
            verdict = verify(
                test_code=task.test_code,
                expected_sha256=task.test_sha256,
                solution=call.code,
                sandbox_factory=self._verifier_factory,
            )
            state.reward, state.label = verdict.reward, verdict.label
            reward, terminated = verdict.reward, True
            observation = f"submitted: {verdict.label}"
        state.observations.append(observation)  # noqa: NAR001
        state.step_s.append(time.perf_counter() - start)  # noqa: NAR001
        truncated = not terminated and len(state.actions) >= self._max_turns  # noqa: NAR001
        if terminated or truncated:
            self.close()
        return observation, reward, terminated, truncated, {"label": state.label}

    def close(self) -> None:
        """Return the episode's sandbox to the pool, if one is held.

        Side effects:
            The pool resets or destroys the sandbox.
        """
        if self._sandbox is not None:
            self._pool.release(sandbox=self._sandbox)
            self._sandbox = None


def replay_episode(env: CodeEnv, saved: EpisodeState) -> EpisodeState:
    """Re-execute `saved`'s actions in `env`, without the model, and return the new state.

    The replay's reward matches the saved one when the environment is deterministic
    for those actions, which is what a replay check asserts.
    """
    env.reset(seed=saved.seed, options={"task_id": saved.task_id, "episode_id": saved.episode_id})
    try:
        for action in saved.actions:
            _, _, terminated, truncated, _ = env.step(action=action)
            if terminated or truncated:
                break
    finally:
        env.close()
    return expect(value=env.state, message="reset sets the state")


def append_episode(path: Path, state: EpisodeState) -> None:
    """Append `state` to the JSONL file at `path`.

    Side effects:
        Creates `path`'s parent folder, and appends one line to `path`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode="a") as file:
        file.write(state.to_json() + "\n")  # noqa: NAR001


def load_episodes(path: Path) -> dict[str, EpisodeState]:
    """Return the episodes `append_episode` wrote, by episode id.

    The last line for an id wins, so an episode written again after a retry or a
    re-run counts once.
    """
    episodes = {}
    for line in path.read_text().splitlines():
        state = EpisodeState.from_json(text=line)
        episodes[state.episode_id] = state
    return episodes


def run_with_retry(
    attempt: Callable[[], EpisodeState], task_id: str, episode_id: str, seed: int, retries: int = 1
) -> EpisodeState:
    """Run `attempt`, retrying infra failures, and return the episode's state.

    Every attempt must use `episode_id`, so a retried episode is one row, not two.

    Args:
        attempt: Runs the episode from `reset` to its end.

    Returns:
        The successful attempt's state, carrying the labels of the infra failures
        before it; or, when every attempt failed, a `dropped` state that is never
        scored.

    Raises:
        Exception: Whatever `attempt` raised that `classify_infra` does not call an
            infra failure. That is a harness bug, and it is never retried.
    """
    failures = []
    for _ in range(retries + 1):  # noqa: NAR001
        try:
            state = attempt()
        except Exception as error:
            label = classify_infra(error=error)
            if label is None:
                raise
            logger.warning(  # noqa: NAR001
                "episode {} hit infra failure {}: {}", episode_id, label, error
            )
            failures.append(label)  # noqa: NAR001
            continue
        state.infra_failures = failures
        return state
    return EpisodeState(
        episode_id=episode_id,
        task_id=task_id,
        seed=seed,
        label="dropped",
        infra_failures=failures,
        dropped=True,
    )
