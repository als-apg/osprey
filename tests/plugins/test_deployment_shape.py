"""The deployment-shape script keeps structure and OSPREY's words, and nothing else.

The script runs on other people's repositories, so the tests plant values of
every kind a facility would not want to leave its host and read the whole
output for them.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[2] / "plugins/osprey/skills/deployment-shape/scripts"


def _load():
    """The script as a module, without a bytecode cache left in the shipped skill."""
    spec = importlib.util.spec_from_file_location("deployment_shape", SCRIPTS / "shape.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = before
    return module


shape = _load()

#: Values a facility keeps to itself. None may stand anywhere in the output.
PRIVATE = [
    "jdoe",
    "Jane Doe",
    "jane.doe@facility.example",
    "ctrl-gw01.facility.example",
    "10.42.7.19",
    "10.42.7.20",
    "10.42.7.21",
    "10.42.7.22",
    "10.42.7.23",
    "198.51.100",
    "203.0.*",
    "48151623",
    "4b12345678901234",
    "1234567.891",
    "/home/jdoe/machine/lattice",
    "SR01C:BPM7:XPOS",
    "SuperSecretToken123",
    "Quench the kicker before injection",
    "hunter2hunter2",
    "internal_helper",
]

PROFILE = """\
# DEVIATION: we keep our own gateway
#   emitted by OSPREY 2026.11.1
name: Jane Doe's ring
provider: anthropic
writes_enabled: true
contract: 1
retries: 250
gateway:
  host: ctrl-gw01.facility.example
  address: 10.42.7.19:5064
  bare: 10.42.7.20
  api: http://10.42.7.21:8080/v1
  10.42.7.22: by-address
  pin: gatewaylib==10.42.7.23
  release: osprey-framework==2026.11.1
  version: 2026.11.1
  url: https://ctrl-gw01.facility.example:8443/api/v2/channels
  token: ${FACILITY_TOKEN}
  subnet: 198.51.100
  subnets: [198.51.100.*, 198.51.100/24, "198.51.100:5064", 203.0.*]
  198.51.100: by-subnet
  passcode: "48151623"
  old_passcode: v48151623
  passcode_pin: gatewaylib==48151623
  version_of_passcode: "1234567.891"
  session: 4b12345678901234
  passcode_version: "48151623"
  python_version: "3.11"
  schemaVersion: 1.2.3
  images.tag: v2026.11.1rc2
paths:
  lattice: /home/jdoe/machine/lattice
  notes: docs/notes.md
users:
  jdoe:
    email: jane.doe@facility.example
    tier: admin
channels:
  - SR01C:BPM7:XPOS.VAL
  - SR01C:BPM7:XPOS
note: Quench the kicker before injection
"""


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    root = tmp_path / "facility-assistant"
    (root / "tiers").mkdir(parents=True)
    (root / "web-terminal-context/jdoe").mkdir(parents=True)
    (root / "apps/tune").mkdir(parents=True)
    (root / "var").mkdir()
    (root / "profile.yml").write_text(PROFILE)
    (root / "tiers/admin.yml").write_text("name: admin\nhooks: [approval, limits]\n")
    (root / "web-terminal-context/jdoe/notes.md").write_text(
        "---\nname: jdoe\ndescription: Quench the kicker before injection\n---\n# Notes\nbody\n"
    )
    (root / "apps/tune/server.py").write_text(
        "from osprey.connectors import read_channel as rc\nimport osprey_facility\n"
        "TOKEN = 'SuperSecretToken123'\n\ndef internal_helper():\n    return rc\n"
    )
    (root / ".env").write_text("FACILITY_TOKEN=hunter2hunter2\n")
    (root / ".env.production").write_text("FACILITY_TOKEN=hunter2hunter2\n")
    (root / "var/state.yml").write_text("token: hunter2hunter2\n")
    (root / "channels.json").write_text(
        json.dumps([{"address": f"SR{n:02d}C:BPM{n}:XPOS.VAL"} for n in range(300)])
    )
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "-A", "-f"], check=True)
    return root


def _run(repository: Path, *extra: str) -> tuple[int, Path]:
    out = repository.parent / "out"
    key = repository.parent / "key"
    code = shape.main([str(repository), "--out", str(out), "--key-file", str(key), *extra])
    return code, out


def _everything(out: Path) -> str:
    files = [file for file in out.rglob("*") if file.is_file()]
    return "\n".join(str(file.relative_to(out)) + "\n" + file.read_text() for file in files)


def test_no_private_value_is_written(repository: Path) -> None:
    code, out = _run(repository)

    assert code == 0
    written = _everything(out)
    for value in PRIVATE:
        assert value not in written, value
    with tarfile.open(out.with_suffix(".tar.gz")) as archive:
        assert any(name.endswith("MANIFEST.json") for name in archive.getnames())


def test_structure_and_osprey_words_are_kept(repository: Path) -> None:
    _, out = _run(repository)

    profile = yaml.safe_load((out / "shape/profile.yml").read_text())
    assert profile["provider"] == "anthropic"
    assert profile["writes_enabled"] is True
    assert profile["contract"] == 1
    assert profile["retries"] == "<int>"
    assert list(profile["gateway"])[:3] == ["host", "address", "bare"]
    assert profile["gateway"]["release"] == "osprey-framework==2026.11.1"
    assert profile["gateway"]["version"] == "2026.11.1"
    assert profile["gateway"]["python_version"] == "3.11"
    assert profile["gateway"]["schemaVersion"] == "1.2.3"
    assert profile["gateway"]["images.tag"] == "v2026.11.1rc2"
    assert profile["gateway"]["bare"].startswith("<ipv4 ")
    assert profile["gateway"]["address"].endswith(":<port>")
    assert profile["gateway"]["token"].startswith("${")
    assert profile["paths"]["lattice"].count("/") == 4
    assert profile["paths"]["notes"].endswith(".md")
    assert len(profile["channels"]) == 2
    assert profile["channels"][0] == profile["channels"][1] + ".VAL"
    assert profile["note"].startswith("<text")


@pytest.mark.parametrize(
    "value",
    [
        "192.0.2",
        "192.0.*",
        "192.0.2.*",
        "192.0/16",
        "192.0.2/24",
        "192.0.2:5064",
        "192.0.2.19.",
        "192.0.2.19.5064",
        "net-192.0.2",
        "${GATEWAY}192.0.2",
    ],
)
def test_part_of_an_address_is_replaced_as_a_value_and_as_a_key(value: str) -> None:
    anon = shape.Anonymiser(b"key", set())

    assert ".0" not in anon.string(value)
    assert ".0" not in anon.key(value)


@pytest.mark.parametrize(
    ("value", "written"),
    [
        ("4711", "<int>"),
        ("48151623", "<int>"),
        ("1234567890123456", "<int>"),
        ("51.5074", "<float>"),
        ("1234567.891", "<float>"),
        ("12345678901234567e10", "<float>"),
        ("12", "12"),
    ],
)
def test_a_quoted_number_is_treated_like_a_bare_one(value: str, written: str) -> None:
    anon = shape.Anonymiser(b"key", set())

    assert anon.string(value) == written


def test_a_release_is_kept_only_where_a_release_is_expected() -> None:
    anon = shape.Anonymiser(b"key", {"version", "subnet", "lib"})
    node = {"version": "1.2.3", "subnet": "1.2.3", "lib": "lib>=1.2.3"}

    written = shape.anonymise(node, anon, full=False)

    assert written["version"] == "1.2.3"
    assert written["subnet"].startswith("<ipv4 ")
    assert written["lib"] == "lib>=1.2.3"
    assert shape.anonymise({"version": "48151623"}, anon, full=False) == {"version": "<int>"}


def test_a_kept_release_equal_to_a_replaced_subnet_does_not_stop_the_run(
    repository: Path,
) -> None:
    (repository / "tiers/admin.yml").write_text("version: 1.2.3\nsubnet: 1.2.3\n")

    code, _ = _run(repository)

    assert code == 0


def test_the_same_name_gets_the_same_placeholder_everywhere(repository: Path) -> None:
    _, out = _run(repository)

    profile = yaml.safe_load((out / "shape/profile.yml").read_text())
    (user,) = profile["users"]
    manifest = json.loads((out / "MANIFEST.json").read_text())
    paths = [row["path"] for row in manifest["files"]]
    assert f"web-terminal-context/{user}/notes.md" in paths
    assert user in profile["paths"]["lattice"].split("/")


def test_secret_files_are_listed_and_never_read(repository: Path) -> None:
    _, out = _run(repository)

    rows = {row["path"]: row for row in json.loads((out / "MANIFEST.json").read_text())["files"]}
    assert rows[".env"] == {"path": ".env", "kind": "not-read"}
    assert rows[".env.production"]["kind"] == "not-read"
    assert rows["var/state.yml"]["kind"] == "not-read"


def test_code_gives_only_its_osprey_imports_and_comments_their_markers(repository: Path) -> None:
    _, out = _run(repository)

    rows = json.loads((out / "MANIFEST.json").read_text())["files"]
    (code,) = [row for row in rows if row["kind"] == "code"]
    assert code["osprey_imports"] == ["osprey.connectors:read_channel", "osprey_facility"]
    assert "… osprey_facility" in code["osprey_lines"]
    (profile,) = [row for row in rows if row["path"] == "profile.yml"]
    assert profile["comments"]["markers"]["DEVIATION"] == 1
    assert profile["comments"]["emitted_by_osprey"] == ["2026.11.1"]


def test_a_long_list_is_summarised_by_shape_unless_full(repository: Path) -> None:
    _, out = _run(repository)
    summary = json.loads((out / "shape/channels.json").read_text())["<list>"]
    assert summary["length"] == 300
    assert summary["shapes"] == [{"shape": "{address}", "count": 300}]

    full = repository.parent / "full"
    key = repository.parent / "key"
    shape.main([str(repository), "--out", str(full), "--key-file", str(key), "--full"])
    assert len(json.loads((full / "shape/channels.json").read_text())) == 300


def test_a_second_run_gives_the_same_placeholders(repository: Path) -> None:
    _, first = _run(repository)
    second = repository.parent / "second"
    key = repository.parent / "key"
    shape.main([str(repository), "--out", str(second), "--key-file", str(key)])

    assert (first / "shape/profile.yml").read_text() == (second / "shape/profile.yml").read_text()


def test_a_value_left_standing_stops_the_run(
    repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def careless(self, text: str) -> str:
        self.replaced.add(text)
        return text

    monkeypatch.setattr(shape.Anonymiser, "_token", careless)

    code, out = _run(repository)

    assert code == 2
    assert not out.with_suffix(".tar.gz").exists()


def test_the_output_may_not_lie_inside_the_repository(repository: Path) -> None:
    with pytest.raises(SystemExit, match="outside the repository"):
        shape.main([str(repository), "--out", str(repository / "shape-out")])


def test_the_vocabulary_holds_osprey_words_and_no_site_names() -> None:
    words = shape.read_vocabulary()
    excluded = set((SCRIPTS / "vocabulary-exclusions.txt").read_text().split())

    assert {"profile.yml", "writes_enabled", "anthropic", "DEVIATION", "tiers"} <= words
    assert not {word for word in words if word.lower() in excluded}


def test_lines_naming_osprey_keep_commands_and_pins_and_no_sentence(repository: Path) -> None:
    (repository / "deploy.sh").write_text(
        "osprey build --profile profiles/jdoe.yml\n"
        "pip install osprey-framework==2026.11.1  # Quench the kicker before injection\n"
        "echo unrelated SuperSecretToken123\n"
    )
    subprocess.run(["git", "-C", str(repository), "add", "-A", "-f"], check=True)

    _, out = _run(repository)

    rows = json.loads((out / "MANIFEST.json").read_text())["files"]
    (script,) = [row for row in rows if row["path"].endswith(".sh")]
    lines = script["osprey_lines"]
    assert "osprey build --profile …" in lines
    assert any("osprey-framework==2026.11.1" in line for line in lines)
    assert len(lines) == 2
    for value in PRIVATE:
        assert value not in _everything(out), value
