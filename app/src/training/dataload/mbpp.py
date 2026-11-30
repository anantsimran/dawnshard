"""mbpp.py -- MBPP problems as a prompt and the test code that grades it.

MBPP (Austin et al., 2021) is 974 short Python problems, each a one-sentence
description, a reference solution and three assert statements. The benchmark samples
from the "full" config's test split (500 rows), as Hugging Face serves it under
`google-research-datasets/mbpp`; `datasets` caches the download.

The prompt shows the description and the first assert, which is how the model learns
the function's name and signature. The verifier runs `test_setup_code` and all three
asserts, so a solution that only special-cases the example it saw still fails.
"""

import random
from dataclasses import dataclass

from datasets import Dataset, load_dataset


@dataclass(frozen=True)
class MbppProblem:
    """One problem: what the model reads, and the tests that grade it."""

    task_id: str
    prompt: str
    test_code: str


def get_mbpp_problems(split: str = "test") -> dict[str, MbppProblem]:
    """Return every problem in `split`, keyed by its task id as a string."""
    rows = load_dataset(path="google-research-datasets/mbpp", name="full", split=split)
    if not isinstance(rows, Dataset):  # noqa: NAR001
        raise TypeError(f"expected one split, got {type(rows).__name__}")  # noqa: NAR001
    problems = {}
    for row in rows.to_list():
        task_id = str(row["task_id"])  # noqa: NAR001
        prompt = f"{row['text']}\nYour code should pass this test:\n{row['test_list'][0]}"
        lines = [row["test_setup_code"], *row["test_list"]]
        test_code = "\n".join(lines).strip() + "\n"  # noqa: NAR001
        problems[task_id] = MbppProblem(task_id=task_id, prompt=prompt, test_code=test_code)
    return problems


def sample_task_ids(problems: dict[str, MbppProblem], num_tasks: int, seed: int) -> list[str]:
    """Return `num_tasks` task ids drawn without replacement, the same for the same seed."""
    task_ids = sorted(problems, key=int)  # noqa: NAR001
    return random.Random(seed).sample(population=task_ids, k=num_tasks)  # noqa: NAR001
