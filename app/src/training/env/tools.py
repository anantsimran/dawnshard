"""tools.py -- the agent's two tools, and parsing a tool call the model emitted.

`TOOLS` is in the OpenAI chat-completions format, which vLLM serves. A malformed
call (unknown tool, arguments that are not JSON, no string `code`, code too long)
parses to a `ToolError`, which the environment returns as the observation: the model
sees its mistake and can fix it, and the episode never crashes on model output.
"""

import json
from dataclasses import dataclass

# Code longer than this is refused. It also keeps every file under Linux's 128 KiB
# limit on one argument, which `DockerSandbox` passes files through.
MAX_CODE_BYTES = 64 * 1024

_CODE_PARAMETERS = {
    "type": "object",
    "properties": {"code": {"type": "string", "description": "A complete Python program."}},
    "required": ["code"],
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Run a Python program in a sandbox with no network, and return its exit"
                " code, stdout and stderr."
            ),
            "parameters": _CODE_PARAMETERS,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": (
                "Submit the final solution: the function definitions only, without tests."
                " This ends the episode."
            ),
            "parameters": _CODE_PARAMETERS,
        },
    },
]
TOOL_NAMES = {tool["function"]["name"] for tool in TOOLS}


@dataclass(frozen=True)
class ToolCall:
    """A well-formed call to one of `TOOLS`."""

    name: str
    code: str


@dataclass(frozen=True)
class ToolError:
    """Why a call could not be parsed, worded for the model to read."""

    message: str


def parse_tool_call(name: str, arguments: str) -> ToolCall | ToolError:
    """Parse one tool call as the model emitted it.

    Args:
        arguments: The call's arguments as the raw JSON string from the model.
    """
    if name not in TOOL_NAMES:
        known = sorted(TOOL_NAMES)  # noqa: NAR001
        return ToolError(message=f"unknown tool {name!r}; call one of {known}")
    try:
        parsed = json.loads(s=arguments)
    except json.JSONDecodeError as error:
        return ToolError(message=f"the arguments are not valid JSON: {error}")
    if not isinstance(parsed, dict) or not isinstance(parsed.get("code"), str):  # noqa: NAR001
        return ToolError(message='the arguments must be a JSON object with a string "code"')
    code = parsed["code"]
    if len(code.encode()) > MAX_CODE_BYTES:  # noqa: NAR001
        return ToolError(message=f"the code is longer than {MAX_CODE_BYTES} bytes")
    return ToolCall(name=name, code=code)
