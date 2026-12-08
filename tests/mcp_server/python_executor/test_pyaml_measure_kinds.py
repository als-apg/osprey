"""``pyaml_measure`` offers and accepts each model's own kinds.

The render has a periodic pyat ring ``SR`` whose measurement file lists ``trm``
and a single-pass pyat line ``LINE`` whose file lists ``orm``. The tool's
``kind`` schema is one deployment-wide literal, so its description lists each
model's kinds: the line is offered no ring-only kind, and a ring-only kind
asked of the line is refused naming the line.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

import pytest
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from osprey.facility.views.facts import read_facts
from osprey.facility.views.outputs import render_facility_outputs
from osprey.mcp_server.python_executor.tools import pyaml_measure
from osprey.mcp_server.python_executor.tools._pyaml_measure_args import (
    kinds,
    model_kinds,
    offered_kinds,
    resolve_measure_args,
)
from tests.facility._pyaml_trees import built_document, measured_tree
from tests.mcp_server.conftest import assert_error


@pytest.fixture(scope="module")
def render(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One render of the ring measuring trm and the line measuring orm."""
    root = tmp_path_factory.mktemp("pyaml-measure-kinds")
    document, facility = built_document(root / "tree", measured_tree())
    rendered = root / "render"
    rendered.mkdir()
    render_facility_outputs(rendered, document, {}, facility)
    (rendered / "config.yml").write_text("project_name: demo\n", encoding="utf-8")
    return rendered


@pytest.fixture(scope="module")
def tool(render: Path) -> Any:
    server = FastMCP("probe")
    pyaml_measure.register(server, render)
    (registered,) = asyncio.run(server.list_tools())
    return registered


def _model_line(description: str, model: str) -> str:
    (line,) = [
        line.strip()
        for line in description.splitlines()
        if re.fullmatch(rf"-\s*{model}:.*", line.strip())
    ]
    return line


def _refusal(render: Path, kind: str, model: str) -> str:
    with pytest.raises(ToolError) as refused:
        resolve_measure_args(
            kind, model, None, None, None, config_path=render / "config.yml", timeout=60
        )
    envelope = assert_error(str(refused.value), error_type="validation_error")
    return str(envelope["error_message"])


# --- the facts the tool reads --------------------------------------------------------


def test_each_model_s_kinds_are_its_measurement_file_s(render: Path):
    assert model_kinds(read_facts(render, "")) == {"LINE": ("orm",), "SR": ("trm",)}


def test_the_offered_kinds_are_those_some_model_lists_in_table_order(render: Path):
    facts = read_facts(render, "")
    offered = offered_kinds(facts)

    assert set(offered) == {"orm", "trm"}
    assert list(offered) == [kind for kind in kinds(facts) if kind in offered]


# --- what the tool advertises --------------------------------------------------------


def test_the_kind_literal_offers_no_kind_no_model_lists(tool: Any):
    enum = tool.parameters["properties"]["kind"]["enum"]

    assert sorted(enum) == ["orm", "trm"]


def test_the_description_lists_each_model_s_own_kinds(tool: Any):
    assert _model_line(tool.description, "LINE") == "- LINE: orm"
    assert _model_line(tool.description, "SR") == "- SR: trm"


def test_the_line_is_offered_no_ring_only_kind(tool: Any):
    line = _model_line(tool.description, "LINE")

    assert "trm" not in line


def test_the_description_keeps_the_tool_s_own_text(tool: Any):
    assert tool.description.startswith(
        "Measure a response matrix or the chromaticity with pyAML on the control target."
    )
    assert "pyaml-tools skill" in tool.description


def test_the_advertised_signature_is_the_tool_s_otherwise(tool: Any):
    properties = tool.parameters["properties"]

    assert set(properties) >= {"kind", "model", "correctors", "modulation", "by"}


# --- what the tool accepts -----------------------------------------------------------


def test_a_ring_only_kind_on_the_line_is_refused_naming_the_line(render: Path):
    message = _refusal(render, "trm", "LINE")

    assert "LINE" in message
    assert message.startswith("trm ")


def test_each_model_s_own_kind_resolves(render: Path):
    line = resolve_measure_args(
        "orm", "LINE", None, None, None, config_path=render / "config.yml", timeout=60
    )
    ring = resolve_measure_args(
        "trm", "SR", None, None, None, config_path=render / "config.yml", timeout=60
    )

    assert (line.kind, line.model) == ("orm", "LINE")
    assert (ring.kind, ring.model) == ("trm", "SR")


def test_a_line_kind_on_the_ring_is_refused_naming_the_ring(render: Path):
    message = _refusal(render, "orm", "SR")

    assert "SR" in message
    assert message.startswith("orm ")
