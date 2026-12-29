"""The grader of an e2e test is never the model the test measures.

A benchmark cell runs the whole kit on one provider and model. A test that
builds its judge on that provider grades the model with itself, and on a
provider the judge has no route to it does not run at all.
"""

from __future__ import annotations

import ast
from pathlib import Path

E2E_ROOT = Path(__file__).parent / "e2e"


def _judges_on_the_measured_provider(source: str) -> list[int]:
    """Lines where ``LLMJudge`` is built with ``provider=e2e_provider()``."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "LLMJudge"):
            continue
        for keyword in node.keywords:
            value = keyword.value
            if (
                keyword.arg == "provider"
                and isinstance(value, ast.Call)
                and getattr(value.func, "id", None) == "e2e_provider"
            ):
                lines.append(node.lineno)
    return lines


def test_the_check_sees_a_judge_built_on_the_measured_provider() -> None:
    assert _judges_on_the_measured_provider("j = LLMJudge(provider=e2e_provider())\n") == [1]
    assert _judges_on_the_measured_provider('j = LLMJudge(provider="als-apg")\n') == []


def test_no_e2e_test_grades_a_run_with_the_model_it_measures() -> None:
    offenders = {
        str(path.relative_to(E2E_ROOT)): lines
        for path in sorted(E2E_ROOT.rglob("*.py"))
        if (lines := _judges_on_the_measured_provider(path.read_text()))
    }
    assert not offenders, f"judge built on the provider under test: {offenders}"
