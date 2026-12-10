import math
from pathlib import Path

import tool_registry as tools


def test_multiplication() -> None:
    result = tools.dispatch({"name": "calculate", "arguments": {
        "operation": "multiply", "a": 6, "b": 7}})
    assert result.ok and result.data == {"value": 42.0}

