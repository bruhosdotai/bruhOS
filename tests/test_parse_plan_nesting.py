import pytest

from bruhos.brain import parse_plan


def test_parse_plan_rejects_deeply_nested_json_as_value_error():
    # Brain output is untrusted: a deeply nested reply must be a rejected
    # plan (ValueError), not a RecursionError the runtime logs as a brain error.
    with pytest.raises(ValueError, match="nested too deeply"):
        parse_plan("[" * 5000 + "]" * 5000)


def test_parse_plan_rejects_deeply_nested_list_as_value_error():
    nested: list = []
    for _ in range(3000):
        nested = [nested]
    with pytest.raises(ValueError, match="nested too deeply"):
        parse_plan(nested)
