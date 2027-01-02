#!/usr/bin/env python3
"""Write an anonymised copy of a deployment repository's shape.

The copy keeps what an upgrade depends on: which files exist, the keys of every
configuration file and how they nest, list lengths, the kind of each value and
which OSPREY names are used. It replaces everything else. A value is kept only
when it is a word OSPREY itself ships (``vocabulary.txt.gz`` beside this file);
any other text becomes a placeholder derived from it with a key that stays on
this machine, so the same original gives the same placeholder in every file and
nothing can be turned back without the key.

Only files git tracks are read. Secret files (``.env`` and its variants, key
and certificate files) are listed by name and never opened. Prose and code are
listed with their size; of code, only the lines importing OSPREY are kept.

Run it at the root of the repository::

    python shape.py            # writes ../osprey-shape-<time>/ and a .tar.gz
    python shape.py --full     # keep long lists whole instead of summarising

It needs PyYAML, which every OSPREY installation has.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import hmac
import json
import os
import platform
import re
import secrets
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_REVISION = 2
VOCABULARY_FILE = Path(__file__).with_name("vocabulary.txt.gz")
KEY_FILE = Path.home() / ".config" / "osprey" / "shape-key"

#: Lists and mappings longer than this are summarised unless ``--full`` is given.
LONG = 200
#: At most this many lines naming OSPREY are kept of one file.
OSPREY_LINES = 200
#: Integers in this range are kept: counts, format numbers, small settings.
SMALL_INTS = range(-1, 100)

#: Never opened, whatever git says. Matched against the file name.
SECRET_NAMES = re.compile(
    r"^(\.env(\..*)?|.*\.(pem|key|crt|cer|p12|pfx|jks|kdbx)|id_(rsa|dsa|ecdsa|ed25519)(\.pub)?"
    r"|\.netrc|\.npmrc|\.pypirc|htpasswd|.*\.htpasswd)$"
)
#: Never opened: state and output zones, should one be tracked by mistake.
SECRET_DIRS = {"var", "build", ".git"}

CONFIG_SUFFIXES = {".yml", ".yaml", ".json", ".toml"}
PROSE_SUFFIXES = {".md", ".rst", ".txt", ""}
EPICS_FIELDS = [
    "VAL",
    "RBV",
    "DESC",
    "SEVR",
    "STAT",
    "EGU",
    "HOPR",
    "LOPR",
    "DRVH",
    "DRVL",
    "PROC",
    "SCAN",
    "PREC",
    "NAME",
    "RTYP",
]

#: Words this script writes itself. They count as vocabulary in the leak check.
OWN_WORDS = [
    "depth",
    "count",
    "shape",
    "kind",
    "target",
    "error",
    "summary",
    "files",
    "comments",
    "markers",
    "headings",
    "front_matter",
    "emitted_by_osprey",
    "osprey_imports",
    "script_version",
    "osprey_packages",
    "osprey_lines",
    "platform",
    "zones",
    "python",
    "long_lists",
    "whole",
    "summarised",
    "above",
    "items",
    "config",
    "prose",
    "code",
    "binary",
    "symlink",
    "submodule",
    "missing",
    "not-read",
    "text",
    "chars",
    "lines",
    "int",
    "float",
    "date",
    "hex",
    "list",
    "map",
    "length",
    "first",
    "shapes",
    "keys",
    "values",
    "email",
    "ipv4",
    "port",
    "url",
    "path",
    "more",
    "unparsed",
    "tag",
    "bytes",
]

_HARD = r":./@=,;|\s\"'`()\[\]{}<>*?!&%+~^\\$#"
_SEGMENT = re.compile(rf"([{_HARD}]+)")
_EMAIL = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")
_URL = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*)://([^/:?#]*)(:\d+)?([/?#].*)?$")
_IPV4 = re.compile(r"^\d{1,3}(\.\d{1,3}){3}(:\d+)?(/\d+)?$")
_HOST_PORT = re.compile(r"^([\w.-]+):(\d{2,5})$")
#: An address or the start of one, wherever it stands: in a URL, a key, a path. Three dotted
#: numbers are enough, and two when ``.*`` or a prefix length follows.
_ADDRESS = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d+)+(?=\.\*|/\d)|\d{1,3}(?:\.\d+){2,})")
_RELEASE = r"[vV]?\d{1,4}(?:\.(?:\d{1,4}|\*)){1,2}(?:(?:a|b|rc|\.dev|\.post)\d{1,4})?"
_RELEASE_ONLY = re.compile(rf"^{_RELEASE}$")
#: A release and the start of an address look the same, so the key decides.
_RELEASE_KEY = re.compile(r"(version|release|tag)$", re.IGNORECASE)
_PIN = re.compile(rf"^([A-Za-z0-9_.\-\[\]]+)\s*(==|>=|<=|~=|!=|>|<)\s*({_RELEASE})$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$")
_HEX = re.compile(r"^[0-9a-fA-F]{16,}$")
_NUMBER = re.compile(r"^-?\d+(\.\d+)?([eE][+-]?\d+)?$")
_ENV_REF = re.compile(r"\$\{([^}]*)\}")
_OSPREY_IMPORT = re.compile(
    r"^\s*(?:from\s+(osprey[\w.]*)\s+import\s+(.+)|import\s+(osprey[\w.]*))"
)
_STAMP_COMMENT = re.compile(r"emitted by OSPREY\s+(\S+)")


class Anonymiser:
    """Replaces what is not vocabulary, the same original always the same way."""

    def __init__(self, key: bytes, vocabulary: set[str]) -> None:
        self._key = key
        self.vocabulary = vocabulary | set(OWN_WORDS) | set(EPICS_FIELDS)
        self.replaced: set[str] = set()
        self.addresses: set[str] = set()

    def _token(self, text: str) -> str:
        digest = hmac.new(self._key, text.encode(), hashlib.sha256).hexdigest()[:8]
        self.replaced.add(text)
        return f"x{digest}"

    def segment(self, text: str) -> str:
        """One run of characters between separators."""
        if not text or text in self.vocabulary:
            return text
        if text.isdigit():
            return text if len(text) <= 2 else "9" * len(text)
        return self._token(text)

    def token(self, text: str) -> str:
        """A string with no free text in it: a name, a path, a channel, a key."""
        if text in self.vocabulary:
            return text
        return "".join(
            self.address(part) if index % 2 else self._segments(part)
            for index, part in enumerate(_ADDRESS.split(text))
        )

    def _segments(self, text: str) -> str:
        return "".join(
            part if index % 2 else self.segment(part)
            for index, part in enumerate(_SEGMENT.split(text))
        )

    def address(self, text: str) -> str:
        """An IPv4 address or the start of one, unless OSPREY ships it, such as ``127.0.0.1``."""
        if text in self.vocabulary:
            return text
        if text.count(".") == 3:  # a shorter one may also be a release that is kept elsewhere
            self.addresses.add(text)
        return f"<ipv4 {self._token(text)}>"

    def path(self, text: str) -> str:
        return "/".join(self.token(part) for part in text.split("/"))

    def scalar(self, value: Any, key: Any = None) -> Any:
        """A single value; ``key`` is the one it stands under, if any."""
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value if value in SMALL_INTS else "<int>"
        if isinstance(value, float):
            return "<float>"
        if not isinstance(value, str):
            return f"<{type(value).__name__}>"
        if _RELEASE_KEY.search(str(key)) and _RELEASE_ONLY.match(value.strip()):
            return value.strip()
        return self.string(value)

    def string(self, text: str) -> str:
        if text == "" or text in self.vocabulary:
            return text
        stripped = text.strip()
        if "\n" in stripped or len(stripped) > 200:
            return f"<text chars={len(text)} lines={text.count(chr(10)) + 1}>"
        if _ENV_REF.search(text):
            parts = _ENV_REF.split(text)
            return "".join(
                "${" + self.token(part) + "}" if index % 2 else (self.string(part) if part else "")
                for index, part in enumerate(parts)
            )
        if _IPV4.match(stripped):
            address = re.split(r"[:/]", stripped)[0]
            port = ":<port>" if ":" in stripped else ""
            return f"{self.address(address)}{port}"
        pin = _PIN.match(stripped)
        if pin:
            return f"{self.token(pin.group(1))}{pin.group(2)}{pin.group(3)}"
        if _NUMBER.match(stripped):
            if not stripped.lstrip("-").isdigit():
                return "<float>"
            return "<int>" if len(stripped) > 2 else stripped
        if _DATE.match(stripped):
            return "<date>"
        if _HEX.match(stripped):
            return f"<hex chars={len(stripped)}>"
        if _EMAIL.match(stripped):
            return f"<email {self._token(stripped.lower())}>"
        url = _URL.match(stripped)
        if url:
            scheme, host, port, rest = url.groups()
            self.vocabulary.add(scheme)
            depth = len([p for p in (rest or "").split("?")[0].split("/") if p])
            return f"{scheme}://{self.token(host)}{':<port>' if port else ''}/<path depth={depth}>"
        host_port = _HOST_PORT.match(stripped)
        if host_port:
            return f"{self.token(host_port.group(1))}:<port>"
        if re.search(r"\s", stripped):
            return f"<text chars={len(text)} lines=1>"
        return self.token(stripped)

    def key(self, key: Any) -> str:
        return self.token(key) if isinstance(key, str) else str(self.scalar(key))


def _shape_of(node: Any) -> str:
    """What an anonymised node looks like with its placeholders made equal."""
    if isinstance(node, dict):
        return "{" + ",".join(sorted(_blank(str(k)) for k in node)) + "}"
    if isinstance(node, list):
        return f"[{len(node)}]"
    return _blank(str(node))


def _blank(text: str) -> str:
    return re.sub(r"x[0-9a-f]{8}", "x", text)


def _top(counter: Counter[str], limit: int = 25) -> list[dict[str, Any]]:
    rows = [{"shape": shape, "count": count} for shape, count in counter.most_common(limit)]
    if len(counter) > limit:
        rows.append({"more": len(counter) - limit})
    return rows


def anonymise(node: Any, anon: Anonymiser, full: bool, under: Any = None) -> Any:
    """The same structure with every key and value passed through ``anon``."""
    if isinstance(node, dict):
        items = [(anon.key(k), anonymise(v, anon, full, under=k)) for k, v in node.items()]
        if len(items) > LONG and not full:
            return {
                "<map>": {
                    "length": len(items),
                    "keys": _top(Counter(_blank(k) for k, _ in items)),
                    "values": _top(Counter(_shape_of(v) for _, v in items)),
                    "first": dict(items[:3]),
                }
            }
        return dict(items)
    if isinstance(node, (list, tuple)):
        values = [anonymise(v, anon, full) for v in node]
        if len(values) > LONG and not full:
            return {
                "<list>": {
                    "length": len(values),
                    "shapes": _top(Counter(_shape_of(v) for v in values)),
                    "first": values[:3],
                }
            }
        return values
    return anon.scalar(node, under)


def _yaml():
    try:
        import yaml
    except ImportError:
        sys.exit(
            "This script needs PyYAML. Run it with the Python that OSPREY is installed in, "
            "for example:  uv run python shape.py   or   uv tool run --from osprey-framework "
            "python shape.py"
        )

    class Loader(yaml.SafeLoader):
        pass

    def tagged(loader, suffix, node):
        if isinstance(node, yaml.MappingNode):
            value: Any = loader.construct_mapping(node, deep=True)
        elif isinstance(node, yaml.SequenceNode):
            value = loader.construct_sequence(node, deep=True)
        else:
            value = loader.construct_scalar(node)
        return {f"<tag !{suffix}>": value}

    Loader.add_multi_constructor("!", tagged)
    return yaml, Loader


def _comments(text: str, anon: Anonymiser) -> dict[str, Any]:
    """What the comments of a YAML file say in OSPREY's own words, and how many there are."""
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("#")]
    found: dict[str, Any] = {"lines": len(lines)} if lines else {}
    markers = Counter(
        word
        for line in lines
        for word in re.findall(r"\b[A-Z][A-Z_]{3,}\b", line)
        if word in anon.vocabulary
    )
    if markers:
        found["markers"] = dict(markers)
    stamps = sorted({m.group(1) for line in lines for m in [_STAMP_COMMENT.search(line)] if m})
    if stamps:
        found["emitted_by_osprey"] = stamps
    return found


def read_config(path: Path, anon: Anonymiser, full: bool) -> tuple[Any, dict[str, Any]]:
    """The anonymised content of one configuration file, and notes for the manifest."""
    text = path.read_text(encoding="utf-8")
    notes: dict[str, Any] = {}
    suffix = path.suffix.lower()
    if suffix == ".json":
        data: Any = json.loads(text)
    elif suffix == ".toml":
        import tomllib

        data = tomllib.loads(text)
    else:
        yaml, loader = _yaml()
        documents = list(yaml.load_all(text, Loader=loader))
        data = documents[0] if len(documents) == 1 else documents
        comments = _comments(text, anon)
        if comments:
            notes["comments"] = comments
    return anonymise(data, anon, full), notes


def read_prose(path: Path, anon: Anonymiser, full: bool) -> dict[str, Any]:
    """Size of a prose file, and its front matter as configuration."""
    text = path.read_text(encoding="utf-8")
    notes: dict[str, Any] = {"lines": text.count("\n") + 1, "chars": len(text)}
    if text.startswith("---\n") and "\n---" in text[4:]:
        yaml, loader = _yaml()
        try:
            front = yaml.load(text[4 : text.index("\n---", 4)], Loader=loader)
        except yaml.YAMLError:
            notes["front_matter"] = "<unparsed>"
        else:
            notes["front_matter"] = anonymise(front, anon, full)
    notes["headings"] = sum(1 for line in text.splitlines() if line.startswith("#"))
    named = osprey_lines(text, anon)
    if named:
        notes["osprey_lines"] = named
    return notes


def osprey_lines(text: str, anon: Anonymiser) -> list[str]:
    """What the lines naming OSPREY say about it, and nothing of the sentence around.

    These are the commands and package pins a deployment's own scripts, images
    and notes use. Of such a line three things are kept, each anonymised like
    any value: a word with ``osprey`` in it, the two words after a bare
    ``osprey`` (the command) when OSPREY ships them, and an option such as
    ``--profile``. Every other word becomes ``…``.
    """
    found = set()
    for line in text.splitlines():
        if "osprey" not in line.lower() or len(line) > 400:
            continue
        kept: list[str] = []
        command = 0
        for word in line.split():
            bare = word.strip("`'\"()[]{},;:")
            if "osprey" in bare.lower():
                kept.append(anon.string(bare))
                command = 2 if bare == "osprey" else 0
            elif command and bare in anon.vocabulary:
                kept.append(bare)
                command -= 1
            elif bare.startswith("-") and len(bare) > 1:
                kept.append(anon.string(bare))
                command = 0
            else:
                command = 0
                if kept[-1:] != ["…"]:
                    kept.append("…")
        found.add(" ".join(kept))
    lines = sorted(found)
    if len(lines) > OSPREY_LINES:
        return [*lines[:OSPREY_LINES], f"<{len(lines) - OSPREY_LINES} more>"]
    return lines


def read_code(path: Path, anon: Anonymiser) -> dict[str, Any]:
    """Size of a code file, its lines naming OSPREY and, for Python, its OSPREY imports."""
    text = path.read_text(encoding="utf-8")
    notes: dict[str, Any] = {"lines": text.count("\n") + 1}
    named = osprey_lines(text, anon)
    if named:
        notes["osprey_lines"] = named
    if path.suffix == ".py":
        imports: set[str] = set()
        for line in text.splitlines():
            match = _OSPREY_IMPORT.match(line)
            if not match:
                continue
            module, names, plain = match.groups()
            if plain:
                imports.add(anon.token(plain))
                continue
            for name in names.replace("(", "").replace(")", "").split(","):
                name = name.split(" as ")[0].strip()
                if name.isidentifier() or name == "*":
                    imports.add(f"{anon.token(module)}:{anon.token(name)}")
        if imports:
            notes["osprey_imports"] = sorted(imports)
    return notes


def tracked_files(root: Path) -> list[tuple[str, str]]:
    """``(mode, path)`` of every file git tracks under ``root``."""
    try:
        listing = subprocess.run(
            ["git", "ls-files", "-s", "-z"],
            cwd=root,
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8", "surrogateescape")
    except (OSError, subprocess.CalledProcessError):
        sys.exit(f"{root} is not a git repository. The script reads only files git tracks.")
    rows = []
    for entry in listing.split("\0"):
        if entry:
            meta, path = entry.split("\t", 1)
            rows.append((meta.split()[0], path))
    return rows


def describe(root: Path, mode: str, relative: str, anon: Anonymiser, full: bool):
    """The manifest row of one tracked file and, for configuration, its content."""
    path = root / relative
    row: dict[str, Any] = {"path": anon.path(relative)}
    parts = relative.split("/")
    if mode == "160000":
        return row | {"kind": "submodule"}, None
    if mode == "120000":
        return row | {"kind": "symlink", "target": anon.path(os.readlink(path))}, None
    if SECRET_NAMES.match(parts[-1]) or SECRET_DIRS.intersection(parts[:-1]):
        return row | {"kind": "not-read"}, None
    if not path.is_file():
        return row | {"kind": "missing"}, None
    row["bytes"] = path.stat().st_size
    suffix = path.suffix.lower()
    try:
        if suffix in CONFIG_SUFFIXES:
            content, notes = read_config(path, anon, full)
            return row | {"kind": "config"} | notes, content
        if suffix in PROSE_SUFFIXES:
            return row | {"kind": "prose"} | read_prose(path, anon, full), None
        return row | {"kind": "code"} | read_code(path, anon), None
    except UnicodeDecodeError:
        return row | {"kind": "binary"}, None
    except Exception as error:
        return row | {"kind": "unparsed", "error": type(error).__name__}, None


def leaks(out: Path, anon: Anonymiser) -> list[str]:
    """Replaced originals that still stand in the output: whole segments, and addresses."""
    kept = {part for word in anon.vocabulary for part in _SEGMENT.split(word)}
    originals = {text for text in anon.replaced if len(text) >= 4 and text not in kept}
    written: set[str] = set()
    addresses: set[str] = set()
    for file in out.rglob("*"):
        if file.is_file():
            text = file.read_text(encoding="utf-8") + "\n" + str(file.relative_to(out))
            written.update(_SEGMENT.split(text))
            addresses.update(_ADDRESS.findall(text))
    return sorted((originals & written) | (anon.addresses & addresses))


def read_vocabulary() -> set[str]:
    """The words OSPREY ships. Read them with ``gunzip -c vocabulary.txt.gz``."""
    with gzip.open(VOCABULARY_FILE, "rt", encoding="utf-8") as handle:
        return set(handle.read().split())


def write_vocabulary(words: set[str]) -> None:
    """Write the word list so that the same words give the same bytes."""
    text = "\n".join(sorted(words)) + "\n"
    with VOCABULARY_FILE.open("wb") as raw, gzip.GzipFile("", "wb", 9, raw, mtime=0) as handle:
        handle.write(text.encode("utf-8"))


def load_key(path: Path) -> bytes:
    """The key placeholders are derived with; made on first use, kept on this machine."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600)
        path.write_bytes(secrets.token_bytes(32))
    return path.read_bytes()


def osprey_packages() -> dict[str, str]:
    """The OSPREY packages installed in this interpreter, with their versions."""
    from importlib.metadata import distributions

    found = {}
    for distribution in distributions():
        name = distribution.metadata["Name"] or ""
        if name.lower().startswith("osprey"):
            found[name] = distribution.version
    return dict(sorted(found.items()))


def extract(root: Path, out: Path, key: bytes, vocabulary: set[str], full: bool) -> dict[str, Any]:
    """Write the anonymised copy of ``root`` into ``out`` and return its summary."""
    yaml, _ = _yaml()
    anon = Anonymiser(key, vocabulary)
    manifest = []
    kinds: Counter[str] = Counter()
    for mode, relative in tracked_files(root):
        row, content = describe(root, mode, relative, anon, full)
        manifest.append(row)
        kinds[row["kind"]] += 1
        if content is not None:
            target = out / "shape" / row["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.suffix == ".json":
                target.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
            else:
                target.write_text(
                    yaml.safe_dump(content, sort_keys=False, allow_unicode=True), encoding="utf-8"
                )
    summary = {
        "script_version": SCRIPT_REVISION,
        "osprey_packages": osprey_packages(),
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.machine()}",
        "zones": {name: (root / name).exists() for name in ("build", "var", ".env", ".osprey")},
        "long_lists": "whole" if full else f"summarised above {LONG} items",
        "files": dict(kinds),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "MANIFEST.json").write_text(
        json.dumps({"summary": summary, "files": manifest}, indent=1) + "\n", encoding="utf-8"
    )
    summary["leaks"] = leaks(out, anon)
    summary["replaced"] = len(anon.replaced)
    return summary


def _words_of(text: str) -> set[str]:
    return {
        part
        for part in _SEGMENT.split(text)[::2]
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{1,60}", part)
    }


def build_vocabulary(trees: list[Path]) -> set[str]:
    """Every word OSPREY's own sources use as a key, a name or a literal."""
    yaml, loader = _yaml()
    words: set[str] = set()

    def keys(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(key, str) and len(node) <= 50:
                    words.add(key)
                    words.update(_words_of(key))
                keys(value)
        elif isinstance(node, list):
            for value in node:
                keys(value)

    for tree in trees:
        for file in tree.rglob("*"):
            if not file.is_file() or {"node_modules", "vendor", "tests"} & set(file.parts):
                continue
            try:
                text = file.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            words.update(_words_of(file.name))
            if file.suffix == ".py":
                try:
                    module = ast.parse(text)
                except SyntaxError:
                    continue
                for node in ast.walk(module):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        words.add(node.name)
                    elif isinstance(node, ast.Name) and node.id.isupper():
                        words.add(node.id)
                    value = node.value if isinstance(node, ast.Constant) else None
                    if isinstance(value, str) and "\n" not in value and " " not in value.strip():
                        words.add(value)
                        words.update(_words_of(value))
            elif file.suffix in {".yml", ".yaml", ".json"}:
                try:
                    for document in yaml.load_all(text, Loader=loader):
                        keys(document)
                except Exception:
                    pass
            if file.suffix in {".j2", ".yml", ".yaml"}:
                for match in re.finditer(r"^\s*-?\s*([A-Za-z_][\w.-]*):", text, re.MULTILINE):
                    words.add(match.group(1))
    return {
        word
        for word in words
        if re.fullmatch(r"[\x21-\x7e]{2,80}", word) and not re.search(r"/(home|Users)/", word)
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("repository", nargs="?", default=".", help="default: this directory")
    parser.add_argument("--out", help="where to write; default: beside the repository")
    parser.add_argument("--full", action="store_true", help="keep long lists whole")
    parser.add_argument("--key-file", default=str(KEY_FILE), help=argparse.SUPPRESS)
    parser.add_argument("--build-vocabulary", nargs="+", metavar="TREE", help=argparse.SUPPRESS)
    parser.add_argument("--exclude-words", metavar="FILE", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.build_vocabulary:
        words = build_vocabulary([Path(tree) for tree in args.build_vocabulary])
        if args.exclude_words:
            excluded = set(Path(args.exclude_words).read_text(encoding="utf-8").split())
            words = {
                word for word in words if not excluded & set(_SEGMENT.split(word.lower())[::2])
            }
        write_vocabulary(words)
        print(f"{len(words)} words -> {VOCABULARY_FILE}")
        return 0

    root = Path(args.repository).resolve()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.out).resolve() if args.out else root.parent / f"osprey-shape-{stamp}"
    if out == root or root in out.parents:
        sys.exit("The output directory must lie outside the repository.")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty.")
    vocabulary = read_vocabulary()
    summary = extract(root, out, load_key(Path(args.key_file)), vocabulary, args.full)

    print(f"Read {sum(summary['files'].values())} tracked files: {summary['files']}")
    print(f"Replaced {summary['replaced']} distinct names and values.")
    if summary["leaks"]:
        print(
            f"STOP: {len(summary['leaks'])} replaced values still stand in the output, "
            f"for example {summary['leaks'][:5]}. Do not send {out}; report this instead."
        )
        return 2
    archive = out.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(out, arcname=out.name)
    print(f"Wrote {out}\n      {archive}")
    print("Read the directory before you send the archive. Nothing has left this machine.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
