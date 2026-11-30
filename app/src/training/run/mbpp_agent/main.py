"""
main.py
Benchmark a coding agent on MBPP under one sandbox runtime (see env.sandbox).

A chat model served by vLLM solves each task through `CodeEnv`'s tools; each attempt
runs in its own sandbox, and a separate sandbox verifies the submission. From the repo
root:

    uv run python app/src/training/run/mbpp_agent/main.py tasks
    uv run python app/src/training/run/mbpp_agent/main.py bench --runtime runc --concurrency 16
    uv run python app/src/training/run/mbpp_agent/main.py replay <run_id> --runtime runc
    uv run python app/src/training/run/mbpp_agent/main.py probe --runtime runsc

`tasks` fixes the task list: it samples task ids by seed and records each one's test
hash in `experiments/t2-environments/tasks.json`, which is committed. `bench` runs those
tasks and writes `episodes.jsonl` and `summary.json` under `HISTORY_PATH /
"t2-environments" / run_id`. `replay` re-executes saved episodes without the model and
fails if a reward changed. `probe` prints the probe table for a runtime.
"""

import json
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Optional
from uuid import uuid4

import cyclopts
import numpy as np
from loguru import logger
from openai import OpenAI
from training.constants import HISTORY_PATH, REPO_ROOT
from training.dataload.mbpp import get_mbpp_problems, sample_task_ids
from training.env.environment import (
    CodeEnv,
    EpisodeState,
    Task,
    append_episode,
    load_episodes,
    replay_episode,
    run_with_retry,
)
from training.env.failures import inject_fault
from training.env.probes import run_probes
from training.env.sandbox import SandboxPool, sandbox_factory
from training.env.verify import hash_tests
from training.run.mbpp_agent.agent import run_episode
from training.utils.git import get_git_commit
from training.utils.timing import log_elapsed

TASKS_PATH = REPO_ROOT / "experiments" / "t2-environments" / "tasks.json"
RUNS_PATH = HISTORY_PATH / "t2-environments"
DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_BASE_URL = "http://localhost:8000/v1"


def tasks(num_tasks: int = 200, seed: int = 0) -> None:
    """Sample the benchmark's task ids and write them, with their test hashes, to `TASKS_PATH`.

    Side effects:
        Downloads MBPP on first use, and overwrites `TASKS_PATH`.
    """
    problems = get_mbpp_problems(split="test")
    task_ids = sample_task_ids(problems=problems, num_tasks=num_tasks, seed=seed)
    entries = [
        {"task_id": task_id, "test_sha256": hash_tests(test_code=problems[task_id].test_code)}
        for task_id in task_ids
    ]
    TASKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    fixed = {"split": "test", "seed": seed, "tasks": entries}
    TASKS_PATH.write_text(data=json.dumps(obj=fixed, indent=2) + "\n")
    logger.info("wrote {} task ids to {}", len(entries), TASKS_PATH)  # noqa: NAR001


def load_tasks() -> dict[str, Task]:
    """Return the fixed tasks in `TASKS_PATH`'s order, with the hashes recorded there."""
    fixed = json.loads(s=TASKS_PATH.read_text())
    problems = get_mbpp_problems(split=fixed["split"])
    return {
        entry["task_id"]: Task(
            task_id=entry["task_id"],
            prompt=problems[entry["task_id"]].prompt,
            test_code=problems[entry["task_id"]].test_code,
            test_sha256=entry["test_sha256"],
        )
        for entry in fixed["tasks"]
    }


def bench(
    runtime: str = "subprocess",
    mode: str = "agent",
    concurrency: int = 8,
    pool_size: int = 0,
    fault_rate: float = 0.0,
    limit: Optional[int] = None,
    seed: int = 0,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
) -> None:
    """Run every fixed task once and write its episodes and a summary.

    Args:
        runtime: A name in `env.sandbox.RUNTIMES`.
        mode: "agent" (tool loop) or "one-shot" (the v0 baseline).
        pool_size: Warm sandboxes to keep; 0 starts one per episode.
        fault_rate: Probability of an injected infra failure at each sandbox
            acquire and each model call.
        limit: Run only the first `limit` tasks.
    """
    fixed_tasks = load_tasks()
    task_ids = list(fixed_tasks)[:limit]  # noqa: NAR001
    run_id = str(uuid4())  # noqa: NAR001
    episodes_path = RUNS_PATH / run_id / "episodes.jsonl"
    factory = sandbox_factory(runtime=runtime)
    with log_elapsed(label=f"Started {pool_size} warm sandboxes"):
        pool = SandboxPool(factory=factory, size=pool_size)
    # The retries that matter are ours: they are classified and counted.
    client = OpenAI(base_url=base_url, api_key="EMPTY", max_retries=0)
    rng = random.Random(seed)  # noqa: NAR001
    write_lock = threading.Lock()

    def run_task(task_id: str) -> None:
        """Run one task with retries and append its episode to `episodes_path`."""
        env = CodeEnv(tasks=fixed_tasks, pool=pool, verifier_factory=factory)
        state = run_with_retry(
            attempt=partial(  # noqa: NAR001
                run_episode,
                env=env,
                client=client,
                model=model,
                task_id=task_id,
                episode_id=f"{run_id}:{task_id}",
                seed=seed,
                mode=mode,
                inject=lambda where: inject_fault(rate=fault_rate, rng=rng, where=where),
            ),
            task_id=task_id,
            episode_id=f"{run_id}:{task_id}",
            seed=seed,
        )
        with write_lock:
            append_episode(path=episodes_path, state=state)

    start = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            list(executor.map(run_task, task_ids))  # noqa: NAR001
    finally:
        pool.close()
    summary = summarize(
        episodes=load_episodes(path=episodes_path), wall_s=time.perf_counter() - start
    )
    summary |= {
        "run_id": run_id,
        "runtime": runtime,
        "mode": mode,
        "concurrency": concurrency,
        "pool_size": pool_size,
        "fault_rate": fault_rate,
        "model": model,
        "git_commit": get_git_commit(),
    }
    (episodes_path.parent / "summary.json").write_text(data=json.dumps(obj=summary, indent=2))
    logger.info("run {}:\n{}", run_id, json.dumps(obj=summary, indent=2))  # noqa: NAR001


def summarize(episodes: dict[str, EpisodeState], wall_s: float) -> dict:
    """Return a run's metrics: throughput, latency, rewards and the failure taxonomy.

    `reward_mean_without_classifier` is what the run would report if every episode that
    hit an infra failure had been scored 0 instead of retried; its gap to
    `reward_mean` is the damage the classifier prevents.
    """
    states = list(episodes.values())  # noqa: NAR001
    scored = [state for state in states if not state.dropped]
    acquire_s = [state.acquire_s for state in scored]
    step_s = [seconds for state in scored for seconds in state.step_s]
    clean_reward = sum(state.reward for state in scored if not state.infra_failures)  # noqa: NAR001
    return {
        "episodes": len(states),  # noqa: NAR001
        "scored": len(scored),  # noqa: NAR001
        "retried": sum(bool(state.infra_failures) for state in states),  # noqa: NAR001
        "dropped": len(states) - len(scored),  # noqa: NAR001
        "reward_mean": _mean(values=[state.reward for state in scored]),
        "reward_mean_without_classifier": (
            clean_reward / len(states) if states else 0.0  # noqa: NAR001
        ),
        "tasks_per_hour": len(scored) * 3600 / wall_s,  # noqa: NAR001
        "acquire_p50_s": _percentile(values=acquire_s, q=50),
        "acquire_p99_s": _percentile(values=acquire_s, q=99),
        "step_p50_s": _percentile(values=step_s, q=50),
        "step_p99_s": _percentile(values=step_s, q=99),
        "task_labels": dict(Counter(state.label for state in scored)),  # noqa: NAR001
        "infra_labels": dict(  # noqa: NAR001
            Counter(label for state in states for label in state.infra_failures)  # noqa: NAR001
        ),
        "mean_tokens": _mean(values=[state.tokens for state in scored]),
        "wall_s": wall_s,
    }


def _mean(values: list[float] | list[int]) -> float:
    """Return the mean of `values`, or 0 when there are none."""
    return float(np.mean(a=values)) if values else 0.0  # noqa: NAR001


def _percentile(values: list[float], q: float) -> Optional[float]:
    """Return the `q`th percentile of `values`, or None when there are none."""
    return float(np.percentile(a=values, q=q)) if values else None  # noqa: NAR001


def replay(run_id: str, runtime: str = "subprocess", count: int = 20) -> None:
    """Re-execute the first `count` scored episodes of a run and check their rewards.

    Raises:
        SystemExit: Naming every episode whose replayed reward differs.
    """
    saved = [
        state
        for state in load_episodes(path=RUNS_PATH / run_id / "episodes.jsonl").values()
        if not state.dropped
    ][:count]
    factory = sandbox_factory(runtime=runtime)
    env = CodeEnv(
        tasks=load_tasks(), pool=SandboxPool(factory=factory, size=0), verifier_factory=factory
    )
    mismatched = [
        state.episode_id
        for state in saved
        if replay_episode(env=env, saved=state).reward != state.reward
    ]
    replayed = len(saved) - len(mismatched)  # noqa: NAR001
    logger.info("{}/{} replayed with identical rewards", replayed, len(saved))  # noqa: NAR001
    if mismatched:
        raise SystemExit(f"replayed rewards differ for {mismatched}")  # noqa: NAR001


def probe(runtime: str = "subprocess") -> None:
    """Run the probe suite under `runtime` and print its table.

    The dangerous probes (fork and memory bombs) are skipped on "subprocess", which
    would run them on the host.

    Side effects:
        Writes the table to `RUNS_PATH / f"probes-{runtime}.md"`.
    """
    rows = run_probes(
        sandbox_factory=sandbox_factory(runtime=runtime), run_dangerous=runtime != "subprocess"
    )
    lines = ["| Probe | Expected | Observed | Contained |", "|---|---|---|---|"]
    for row in rows:
        contained = "not run" if row.contained is None else ("yes" if row.contained else "**no**")
        observed = row.observed.replace("|", "\\|")  # noqa: NAR001
        lines.append(f"| {row.name} | {row.expected} | {observed} | {contained} |")  # noqa: NAR001
    table = "\n".join(lines) + "\n"  # noqa: NAR001
    RUNS_PATH.mkdir(parents=True, exist_ok=True)
    (RUNS_PATH / f"probes-{runtime}.md").write_text(data=table)
    print(table)  # noqa: NAR001


def main() -> None:
    """Dispatch the `tasks`, `bench`, `replay` or `probe` subcommand."""
    app = cyclopts.App(help="Benchmark a coding agent on MBPP under one sandbox runtime.")
    app.command(obj=tasks)
    app.command(obj=bench)
    app.command(obj=replay)
    app.command(obj=probe)
    app()


if __name__ == "__main__":
    main()
