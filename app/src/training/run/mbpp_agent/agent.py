"""agent.py -- the agent loop: a chat model drives `CodeEnv` through tool calls.

Each turn sends the transcript to an OpenAI-compatible server (vLLM here) at
temperature 0 with thinking off, passes every tool call to `env.step`, and appends the
observation as a tool message. The episode stops at `submit`, at the environment's turn
limit, or when the model has spent its token budget.

"one-shot" mode is the v0 baseline: no tools, one reply, and its last fenced code
block is submitted as is.
"""

import json
import re
from collections.abc import Callable
from typing import cast

from openai import OpenAI, omit
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from training.env.constants import MAX_TURNS, TOKEN_BUDGET
from training.env.environment import CodeEnv, EpisodeState
from training.env.tools import TOOLS
from training.utils.expect import expect

AGENT_PROMPT = (
    "You solve Python programming tasks. Use run_python to try your code, then call"
    " submit with the final solution: the function definitions only, without tests."
)
ONE_SHOT_PROMPT = (
    "You solve Python programming tasks. Reply with the complete solution, the function"
    " definitions only, in one ```python code block."
)
NUDGE = "Call run_python to test your code, or submit to finish."
# Qwen3's chat template reads this through vLLM; other servers ignore it.
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}

_CODE_BLOCK = re.compile(pattern=r"```(?:python)?\n(.*?)```", flags=re.DOTALL)


def extract_code(text: str) -> str:
    """Return the last fenced code block in `text`, or all of `text` if it has none."""
    blocks = _CODE_BLOCK.findall(string=text)
    return blocks[-1] if blocks else text


def run_episode(
    env: CodeEnv,
    client: OpenAI,
    model: str,
    task_id: str,
    episode_id: str,
    seed: int,
    mode: str,
    inject: Callable[[str], None],
    token_budget: int = TOKEN_BUDGET,
) -> EpisodeState:
    """Run one episode to its end and return its state.

    Args:
        mode: "agent" for the tool loop, "one-shot" for the v0 baseline.
        inject: Called with "sandbox" before the episode starts and "model" before
            every model call; raises an injected infra failure, or does nothing.

    Raises:
        InfraError, openai.APIError: When the harness or the model server failed.
            The caller classifies them and retries under the same `episode_id`.

    Side effects:
        Appends the transcript and token count to `env.state`, and releases the
        episode's sandbox on every path.
    """
    inject("sandbox")  # noqa: NAR001
    prompt, _ = env.reset(seed=seed, options={"task_id": task_id, "episode_id": episode_id})
    state = expect(value=env.state, message="reset sets the state")
    system_prompt = AGENT_PROMPT if mode == "agent" else ONE_SHOT_PROMPT
    state.messages += [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    # `TOOLS` and the transcript are plain dicts so they serialize; these are their shapes.
    tools = cast(typ=list[ChatCompletionToolParam], val=TOOLS) if mode == "agent" else omit
    try:
        for _ in range(MAX_TURNS):  # noqa: NAR001
            inject("model")  # noqa: NAR001
            response = client.chat.completions.create(
                model=model,
                messages=cast(typ=list[ChatCompletionMessageParam], val=state.messages),
                tools=tools,
                temperature=0,
                extra_body=NO_THINKING,
            )
            state.tokens += response.usage.total_tokens if response.usage else 0
            message = response.choices[0].message
            calls = [call for call in message.tool_calls or [] if call.type == "function"]
            state.messages.append(  # noqa: NAR001
                {
                    "role": "assistant",
                    "content": message.content or "",
                    **({"tool_calls": [call.model_dump() for call in calls]} if calls else {}),
                }
            )
            if mode == "one-shot":
                code = extract_code(text=message.content or "")
                env.step(action={"name": "submit", "arguments": json.dumps(obj={"code": code})})
                break
            if not calls:
                state.messages.append({"role": "user", "content": NUDGE})  # noqa: NAR001
                continue
            if _step_calls(env=env, state=state, calls=calls) or state.tokens >= token_budget:
                break
    finally:
        env.close()
    return state


def _step_calls(env: CodeEnv, state: EpisodeState, calls: list) -> bool:
    """Pass each tool call to `env.step` and append its observation; return whether done.

    Side effects:
        Appends one tool message per executed call to `state.messages`.
    """
    for call in calls:
        observation, _, terminated, truncated, _ = env.step(
            action={"name": call.function.name, "arguments": call.function.arguments}
        )
        state.messages.append(  # noqa: NAR001
            {"role": "tool", "tool_call_id": call.id, "content": observation}
        )
        if terminated or truncated:
            return True
    return False
