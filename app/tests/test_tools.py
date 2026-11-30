import json

from training.env.tools import MAX_CODE_BYTES, ToolCall, ToolError, parse_tool_call


def test_well_formed_call_parses():
    call = parse_tool_call(name="run_python", arguments=json.dumps(obj={"code": "print(1)"}))
    assert call == ToolCall(name="run_python", code="print(1)")


def test_malformed_json_is_an_error_not_an_exception():
    assert isinstance(parse_tool_call(name="submit", arguments='{"code": "x"'), ToolError)  # noqa: NAR001


def test_unknown_tool_is_an_error():
    assert isinstance(parse_tool_call(name="rm_rf", arguments="{}"), ToolError)  # noqa: NAR001


def test_missing_or_non_string_code_is_an_error():
    for arguments in ["{}", '{"code": 3}', "[1]"]:
        assert isinstance(parse_tool_call(name="submit", arguments=arguments), ToolError)  # noqa: NAR001


def test_code_over_the_limit_is_an_error():
    arguments = json.dumps(obj={"code": "x" * (MAX_CODE_BYTES + 1)})
    assert isinstance(parse_tool_call(name="run_python", arguments=arguments), ToolError)  # noqa: NAR001
