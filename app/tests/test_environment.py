import json

import pytest
from training.env.environment import (
    CodeEnv,
    EpisodeState,
    Task,
    append_episode,
    load_episodes,
    replay_episode,
    run_with_retry,
)
from training.env.failures import InfraError
from training.env.sandbox import SandboxPool, SubprocessSandbox
from training.env.verify import hash_tests

TESTS = "assert add(1, 2) == 3\n"
TASK = Task(
    task_id="t1", prompt="Write add.", test_code=TESTS, test_sha256=hash_tests(test_code=TESTS)
)
ADD = "def add(a, b):\n    return a + b\n"


def call(name, code):
    return {"name": name, "arguments": json.dumps(obj={"code": code})}


@pytest.fixture
def env():
    env = CodeEnv(
        tasks={TASK.task_id: TASK},
        pool=SandboxPool(factory=SubprocessSandbox, size=0),
        verifier_factory=SubprocessSandbox,
        max_turns=3,
    )
    yield env
    env.close()


def start(env):
    return env.reset(seed=7, options={"task_id": "t1", "episode_id": "run:t1"})


def test_reset_returns_the_prompt(env):
    prompt, info = start(env=env)
    assert prompt == "Write add."
    assert info == {"episode_id": "run:t1"}


def test_run_python_then_submit(env):
    start(env=env)
    observation, reward, terminated, truncated, _ = env.step(
        action=call(name="run_python", code=ADD + "print(add(2, 2))")
    )
    assert observation.startswith("exit code 0\nstdout:\n4\n")
    assert (reward, terminated, truncated) == (0.0, False, False)
    _, reward, terminated, _, info = env.step(action=call(name="submit", code=ADD))
    assert (reward, terminated, info) == (1.0, True, {"label": "passed"})


def test_malformed_call_is_an_error_observation(env):
    start(env=env)
    observation, reward, terminated, truncated, _ = env.step(
        action={"name": "run_python", "arguments": "{not json"}
    )
    assert observation.startswith("error: the arguments are not valid JSON")
    assert (reward, terminated, truncated) == (0.0, False, False)


def test_turn_limit_truncates(env):
    start(env=env)
    for _ in range(3):  # noqa: NAR001
        _, _, terminated, truncated, info = env.step(action=call(name="run_python", code="pass"))
    assert (terminated, truncated, info) == (False, True, {"label": "no_submit"})


def test_episode_state_round_trips_and_replays(env):
    start(env=env)
    env.step(action=call(name="run_python", code="print(1)"))
    env.step(action=call(name="submit", code=ADD))
    saved = EpisodeState.from_json(text=env.state.to_json())
    assert saved == env.state
    replayed = replay_episode(env=env, saved=saved)
    assert replayed.reward == saved.reward == 1.0
    assert replayed.observations == saved.observations


def test_retry_reuses_the_episode_id_and_is_counted_once(tmp_path):
    attempts = []

    def attempt():
        attempts.append(1)  # noqa: NAR001
        if len(attempts) == 1:  # noqa: NAR001
            raise InfraError(label="sandbox_start", message="injected")
        return EpisodeState(episode_id="run:t1", task_id="t1", seed=0, reward=1.0)

    state = run_with_retry(attempt=attempt, task_id="t1", episode_id="run:t1", seed=0)
    assert state.infra_failures == ["sandbox_start"]
    assert not state.dropped
    path = tmp_path / "episodes.jsonl"
    append_episode(path=path, state=state)
    append_episode(path=path, state=state)
    assert list(load_episodes(path=path)) == ["run:t1"]  # noqa: NAR001


def test_episode_is_dropped_when_the_retry_fails_too():
    def attempt():
        raise InfraError(label="model_503", message="unavailable")

    state = run_with_retry(attempt=attempt, task_id="t1", episode_id="run:t1", seed=0)
    assert state.dropped
    assert state.infra_failures == ["model_503", "model_503"]


def test_harness_bugs_are_not_retried():
    def attempt():
        raise KeyError("task_id")  # noqa: NAR001

    with pytest.raises(KeyError):
        run_with_retry(attempt=attempt, task_id="t1", episode_id="run:t1", seed=0)
