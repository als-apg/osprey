"""Tests for the changelog-fragment gate and fold.

The fragment file's *name* carries meaning — its leading digits become the
issue reference in the shipped changelog — so most of what can go wrong here
goes wrong quietly: a fragment nobody can parse, a reference printed twice, a
date read as an issue number. Every rule therefore has a negative control, and
the sharp edges (``2026-cleanup.changed.md`` → ``(#2026)``; a slug fragment
allowed to write its own ``(#735, #737)``) are pinned as behaviour rather than
left to be rediscovered.

No test here creates a git repository.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests._scoped_stdlib import scoped
from tests._tree_scan import tracked_files

_MODULE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "changelog_fragments.py"
_spec = importlib.util.spec_from_file_location("changelog_fragments", _MODULE_PATH)
assert _spec and _spec.loader
cf = importlib.util.module_from_spec(_spec)
# import-time required because scripts/ is not a package: changelog_fragments.py is
# loaded by path and registered in sys.modules before exec so @dataclass can resolve
# annotations through cls.__module__.
sys.modules[_spec.name] = cf
_spec.loader.exec_module(cf)


def write(directory: Path, name: str, text: str) -> Path:
    """Drop a fragment into *directory* and hand back its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


# A Path method stand-in keeps the receiver its callers bind positionally.
def refuse_io(self, *args, **kwargs):  # noqa: ARG001
    """A `Path` method stand-in that fails the way a read-only file does."""
    raise PermissionError(13, "Permission denied")


class TestParseFragmentName:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            pytest.param(
                "745.fixed.md", ("745", "fixed", "745"), id="an-issue-number-name-carries-the-ref"
            ),
            # `745-gate` names the issue and says which of its fixes this is.
            pytest.param(
                "745-gate.fixed.md",
                ("745-gate", "fixed", "745"),
                id="an-issue-number-with-a-slug-suffix-still-carries-the-ref",
            ),
            pytest.param("gate.fixed.md", ("gate", "fixed", None), id="a-slug-name-has-no-ref"),
            # Documented sharp edge: the leading digits ARE the issue reference.
            # `2026-cleanup.changed.md` renders `(#2026)`. The rule cannot tell a
            # year from an issue, so the README tells contributors not to start a
            # name with a date.
            pytest.param(
                "2026-cleanup.changed.md",
                ("2026-cleanup", "changed", "2026"),
                id="a-leading-date-is-read-as-an-issue-number",
            ),
            pytest.param(
                "web_terminal2.added.md",
                ("web_terminal2", "added", None),
                id="underscores-and-digits-inside-a-slug-are-fine",
            ),
        ],
    )
    def test_parse_fragment_name(self, name, expected):
        assert cf.parse_fragment_name(name) == expected

    @pytest.mark.parametrize(
        "filename",
        [
            "745.Fixed.md",  # the type is lower-case only
            "issue.745.md",  # digits are not a type
            "745.fixed.txt",  # not markdown
            "745.fixed.md.bak",
            "-745.fixed.md",  # a name starts with a letter or a digit
            ".fixed.md",  # no name at all
            "745.md",  # no type segment
            "README.md",  # skipped by name, never parsed
        ],
    )
    def test_names_outside_the_grammar_are_rejected(self, filename):
        with pytest.raises(cf.FragmentError) as excinfo:
            cf.parse_fragment_name(filename)
        message = str(excinfo.value)
        assert message.startswith(f"{filename}: ")
        assert "<name>.<type>.md" in message

    def test_an_unknown_type_names_every_type(self):
        with pytest.raises(cf.FragmentError) as excinfo:
            cf.parse_fragment_name("745.tweaked.md")
        message = str(excinfo.value)
        assert 'unknown type "tweaked"' in message
        for type_ in cf.TYPES:
            assert type_ in message
        assert "renders nothing" in message

    @pytest.mark.parametrize("type_", cf.TYPES)
    def test_every_type_in_the_vocabulary_parses(self, type_):
        assert cf.parse_fragment_name(f"745.{type_}.md") == ("745", type_, "745")


class TestHeadingVocabulary:
    """`TYPE_HEADING_RE` spells the headings out by hand — it is part of the
    module contract — so it is the one place the rendered vocabulary can still
    drift from `TYPES`. Pin it to the derived tables."""

    def test_the_heading_regex_matches_exactly_the_rendered_headings(self):
        assert cf.HEADING_ORDER == (
            "Added",
            "Changed",
            "Deprecated",
            "Removed",
            "Fixed",
            "Security",
        )
        for heading in cf.HEADING_ORDER:
            assert cf.TYPE_HEADING_RE.match(f"### {heading}")
        assert not cf.TYPE_HEADING_RE.match("### Internal")
        assert cf.TYPE_HEADING_RE.pattern.count("|") == len(cf.HEADING_ORDER) - 1


class TestNormalizeLines:
    def test_crlf_becomes_lf(self):
        assert cf.normalize_lines("first\r\nsecond\r\n") == ["first", "second"]

    def test_a_lone_cr_becomes_lf(self):
        assert cf.normalize_lines("first\rsecond\r") == ["first", "second"]

    def test_leading_and_trailing_blank_lines_are_stripped(self):
        assert cf.normalize_lines("\n\n  \nbody\n\n   \n") == ["body"]

    def test_interior_blank_lines_survive(self):
        assert cf.normalize_lines("lead-in\n\n- sub\n") == ["lead-in", "", "- sub"]

    def test_interior_indentation_survives(self):
        assert cf.normalize_lines("lead-in\n    indented\n") == ["lead-in", "    indented"]

    def test_a_blank_file_is_no_lines(self):
        assert cf.normalize_lines("\n  \n\t\n") == []
        assert cf.normalize_lines("") == []


class TestOpeningParagraphEnd:
    def test_a_single_line_ends_at_itself(self):
        assert cf.opening_paragraph_end(["one sentence."]) == 0

    def test_a_hand_wrapped_paragraph_ends_at_its_last_line(self):
        assert cf.opening_paragraph_end(["wrapped at about", "seventy-eight columns."]) == 1

    def test_a_blank_line_ends_the_paragraph(self):
        lines = ["lead-in:", "", "- one", "- two"]
        assert cf.opening_paragraph_end(lines) == 0

    def test_a_column_zero_sub_bullet_ends_the_paragraph_without_a_blank_line(self):
        lines = ["lead-in:", "- one", "- two"]
        assert cf.opening_paragraph_end(lines) == 0

    @pytest.mark.parametrize("marker", ["- item", "* item", "+ item", "```python"])
    def test_every_column_zero_marker_ends_the_paragraph(self, marker):
        assert cf.opening_paragraph_end(["lead-in:", marker]) == 0

    def test_a_continuation_line_opening_with_bold_does_not_end_the_paragraph(self):
        """`**` is not a list marker — `[-*+]\\s` needs whitespace after it."""
        lines = ["A wrapped sentence that continues with", "**emphasis** and keeps going."]
        assert cf.opening_paragraph_end(lines) == 1

    def test_an_indented_sub_bullet_does_not_end_the_paragraph(self):
        """The patterns are anchored at column 0; an indented line is prose."""
        assert cf.opening_paragraph_end(["lead-in:", "  - indented"]) == 1

    def test_an_empty_body_yields_zero(self):
        assert cf.opening_paragraph_end([]) == 0


class TestLoadFragment:
    def test_a_plain_fragment_loads(self, tmp_path):
        path = write(tmp_path, "745.changed.md", "Changelog entries now live in fragments.\n")
        fragment = cf.load_fragment(path)
        assert (fragment.name, fragment.type, fragment.ref) == ("745", "changed", "745")
        assert fragment.lines == ("Changelog entries now live in fragments.",)
        assert fragment.path == path

    def test_the_body_is_normalized_on_the_way_in(self, tmp_path):
        path = write(tmp_path, "gate.fixed.md", "\r\n\r\nWindows wrote this.\r\n\r\n")
        assert cf.load_fragment(path).lines == ("Windows wrote this.",)

    def test_a_bold_opener_is_prose(self, tmp_path):
        path = write(tmp_path, "745.changed.md", "**Breaking change:** the flag is gone.\n")
        assert cf.load_fragment(path).lines[0] == "**Breaking change:** the flag is gone."

    def test_sub_bullets_and_fences_survive(self, tmp_path):
        body = "The gate now checks two things:\n\n- a fragment exists\n- nobody hand-edited\n"
        fragment = cf.load_fragment(write(tmp_path, "745.added.md", body))
        assert fragment.lines == (
            "The gate now checks two things:",
            "",
            "- a fragment exists",
            "- nobody hand-edited",
        )
        assert cf.opening_paragraph_end(fragment.lines) == 0

    @pytest.mark.parametrize(
        "first_line",
        ["- a bullet", "* a bullet", "+ a bullet", "# a heading", "###### a heading", "```", "~~~"],
    )
    def test_a_marker_on_the_first_line_is_rejected(self, tmp_path, first_line):
        path = write(tmp_path, "745.fixed.md", f"{first_line}\nrest\n")
        with pytest.raises(cf.FragmentError) as excinfo:
            cf.load_fragment(path)
        assert "must open with prose" in str(excinfo.value)

    @pytest.mark.parametrize(
        ("name", "text", "message"),
        [
            pytest.param("745.fixed.md", "", "write one user-facing sentence", id="empty-body"),
            pytest.param(
                "745.fixed.md", "\n\n", "write one user-facing sentence", id="blank-lines-body"
            ),
            pytest.param(
                "745.fixed.md", "   \n\t\n", "write one user-facing sentence", id="whitespace-body"
            ),
            pytest.param(
                "745.fixed.md",
                "The gate no longer double-counts. (#745)\n",
                "comes from the filename",
                id="ref-bearing-name-repeating-the-ref",
            ),
            # Rejected on the name alone, before the file is read.
            pytest.param("745.tweaked.md", "body\n", 'unknown type "tweaked"', id="bad-name"),
        ],
    )
    def test_a_malformed_fragment_is_rejected_with_its_reason(self, tmp_path, name, text, message):
        path = write(tmp_path, name, text)
        with pytest.raises(cf.FragmentError) as excinfo:
            cf.load_fragment(path)
        assert message in str(excinfo.value)

    def test_bytes_that_are_not_utf8_are_rejected(self, tmp_path):
        tmp_path.mkdir(parents=True, exist_ok=True)
        path = tmp_path / "745.fixed.md"
        path.write_bytes(b"caf\xe9 au lait\n")
        with pytest.raises(cf.FragmentError) as excinfo:
            cf.load_fragment(path)
        assert "not valid UTF-8" in str(excinfo.value)
        assert "745.fixed.md" in str(excinfo.value)

    def test_a_file_that_cannot_be_read_is_a_fragment_error(self, tmp_path, monkeypatch):
        """Contributor-fixable like every other malformed fragment, so
        `validate_dir` lists it instead of the gate dying on a traceback."""
        path = write(tmp_path, "745.fixed.md", "A bug.\n")
        monkeypatch.setattr(Path, "read_text", refuse_io)
        with pytest.raises(cf.FragmentError) as excinfo:
            cf.load_fragment(path)
        assert str(excinfo.value).startswith("745.fixed.md: cannot read")
        assert "Permission denied" in str(excinfo.value)

    def test_the_ref_check_reads_the_opening_paragraph_not_the_last_line(self, tmp_path):
        body = "A wrapped sentence that runs on\nand ends with the reference. (#745)\n\n- detail\n"
        with pytest.raises(cf.FragmentError):
            cf.load_fragment(write(tmp_path, "745.fixed.md", body))

    def test_a_ref_further_down_the_body_is_left_alone(self, tmp_path):
        """Only the line the fold would append to is checked."""
        body = "The gate landed.\n\n- it supersedes the union driver (#729)\n"
        assert cf.load_fragment(write(tmp_path, "745.fixed.md", body)).ref == "745"

    def test_a_slug_fragment_may_write_its_own_refs(self, tmp_path):
        """No ref comes from `gate`, so the text has to supply one itself."""
        path = write(tmp_path, "gate.fixed.md", "Seven issues from the wave. (#735, #737)\n")
        fragment = cf.load_fragment(path)
        assert fragment.ref is None
        assert fragment.lines[-1].endswith("(#735, #737)")

    def test_a_slug_fragment_may_even_write_a_single_ref(self, tmp_path):
        path = write(tmp_path, "gate.fixed.md", "One issue, named by hand. (#735)\n")
        assert cf.load_fragment(path).ref is None

    def test_a_byte_order_mark_is_stripped(self, tmp_path):
        """Windows editors write one by default; it is invisible in the changelog."""
        path = tmp_path / "745.fixed.md"
        path.write_bytes("\ufeffThe gate no longer eats the last line.\n".encode("utf-8"))
        fragment = cf.load_fragment(path)
        assert fragment.lines[0] == "The gate no longer eats the last line."
        assert "\ufeff" not in "".join(cf.render_bullet(fragment))


class TestValidateDir:
    def test_a_missing_directory_is_empty_not_an_error(self, tmp_path):
        assert cf.validate_dir(tmp_path / "nope") == ([], [])

    def test_an_empty_directory_is_empty(self, tmp_path):
        (tmp_path / "changelog.d").mkdir()
        assert cf.validate_dir(tmp_path / "changelog.d") == ([], [])

    def test_the_readme_is_never_validated(self, tmp_path):
        """It opens with a heading, which would fail every body rule."""
        write(tmp_path, cf.KEEP, "# Changelog fragments\n\nHow to write one.\n")
        assert cf.validate_dir(tmp_path) == ([], [])

    def test_fragments_come_back_in_filename_order(self, tmp_path):
        write(tmp_path, "745.fixed.md", "Second alphabetically.\n")
        write(tmp_path, "100.added.md", "First alphabetically.\n")
        write(tmp_path, "gate.changed.md", "Last alphabetically.\n")
        fragments, errors = cf.validate_dir(tmp_path)
        assert errors == []
        assert [f.path.name for f in fragments] == [
            "100.added.md",
            "745.fixed.md",
            "gate.changed.md",
        ]

    def test_every_offender_is_reported_not_just_the_first(self, tmp_path):
        write(tmp_path, "745.tweaked.md", "bad type\n")
        write(tmp_path, "746.fixed.md", "- bad body\n")
        write(tmp_path, "747.fixed.md", "")
        write(tmp_path, "good.added.md", "This one is fine.\n")
        fragments, errors = cf.validate_dir(tmp_path)
        assert [f.path.name for f in fragments] == ["good.added.md"]
        assert len(errors) == 3
        assert [e.split(":")[0] for e in errors] == [
            "745.tweaked.md",
            "746.fixed.md",
            "747.fixed.md",
        ]

    def test_a_name_outside_the_grammar_is_an_error(self, tmp_path):
        write(tmp_path, "notes.md", "This is not a fragment.\n")
        fragments, errors = cf.validate_dir(tmp_path)
        assert fragments == []
        assert len(errors) == 1
        assert "<name>.<type>.md" in errors[0]
        for type_ in cf.TYPES:
            assert type_ in errors[0]

    def test_a_subdirectory_is_an_error(self, tmp_path):
        (tmp_path / "drafts").mkdir()
        write(tmp_path / "drafts", "745.fixed.md", "Hidden away.\n")
        fragments, errors = cf.validate_dir(tmp_path)
        assert fragments == []
        assert errors == [f"drafts/: {cf.FRAGMENT_DIR}/ is flat — no subdirectories"]

    def test_files_that_are_not_markdown_are_ignored(self, tmp_path):
        (tmp_path / ".DS_Store").write_bytes(b"\x00\x01")
        write(tmp_path, "notes.txt", "scratch\n")
        write(tmp_path, "745.fixed.md", "The one real fragment.\n")
        fragments, errors = cf.validate_dir(tmp_path)
        assert [f.path.name for f in fragments] == ["745.fixed.md"]
        assert errors == []

    def test_an_internal_fragment_is_valid(self, tmp_path):
        write(tmp_path, "745.internal.md", "Refactored the loader; nobody sees this.\n")
        fragments, errors = cf.validate_dir(tmp_path)
        assert errors == []
        assert fragments[0].type == "internal"


class TestUnreleasedSpan:
    """`## [Unreleased]` is located the same way by both subcommands."""

    CHANGELOG = [
        "# Changelog",
        "",
        "All notable changes are recorded here.",
        "",
        "## [Unreleased]",
        "",
        "### Fixed",
        "",
        "- the gate no longer double-counts (#745)",
        "",
        "## [2026.8.0] - 2026-08-20",
        "",
        "### Added",
        "",
        "- the first release",
    ]

    def test_the_span_brackets_the_block(self):
        heading, end = cf.unreleased_span(self.CHANGELOG)
        assert (heading, end) == (4, 10)
        assert self.CHANGELOG[heading] == "## [Unreleased]"
        assert self.CHANGELOG[heading + 1 : end] == [
            "",
            "### Fixed",
            "",
            "- the gate no longer double-counts (#745)",
            "",
        ]

    @pytest.mark.parametrize(
        ("lines", "expected"),
        [
            pytest.param(
                ["## [Unreleased]", "", "- a bullet", "", "## [2026.8.0] - 2026-08-20"],
                (0, 4),
                id="a-heading-on-the-first-line-is-found",
            ),
            # `## Notes` is prose inside the section — the terminator needs `[`.
            pytest.param(
                ["## [Unreleased]", "", "## Notes", "", "- still unreleased"],
                (0, 5),
                id="a-bracket-less-heading-does-not-end-the-block",
            ),
            # A release in preparation has no date yet; it still closes the section.
            pytest.param(
                ["## [Unreleased]", "", "## [2026.8.0]", "", "- shipped"],
                (0, 2),
                id="a-release-heading-without-a-date-ends-the-block",
            ),
            pytest.param(
                ["# Changelog", "", "## [Unreleased]", "", "### Fixed", "", "- one"],
                (2, 7),
                id="the-last-section-runs-to-the-end-of-the-file",
            ),
            pytest.param(
                ["## [Unreleased]   ", "", "- a bullet"],
                (0, 3),
                id="a-heading-with-trailing-spaces-matches",
            ),
            pytest.param(
                ["## [Unreleased]", "", "## [2026.8.0]", "", "## [Unreleased]"],
                (0, 2),
                id="the-first-heading-wins",
            ),
        ],
    )
    def test_unreleased_span(self, lines, expected):
        assert cf.unreleased_span(lines) == expected

    def test_an_empty_block_still_has_a_span(self):
        lines = ["## [Unreleased]", "", "## [2026.8.0] - 2026-08-20"]
        heading, end = cf.unreleased_span(lines)
        assert (heading, end) == (0, 2)
        assert lines[heading + 1 : end] == [""]

    @pytest.mark.parametrize(
        "lines",
        [
            [],
            ["# Changelog", "", "## [2026.8.0] - 2026-08-20"],
            ["## [Unreleased] - 2026-08-20"],  # a date makes it a release heading
            ["### [Unreleased]"],  # wrong level
            ["## Unreleased"],  # no brackets
            ["  ## [Unreleased]"],  # not at column 0
        ],
    )
    def test_a_missing_heading_is_none(self, lines):
        assert cf.unreleased_span(lines) is None


class TestIsEmptyBlock:
    @pytest.mark.parametrize("block", [[], [""], ["", "  "], ["\t", "", "   "]])
    def test_blank_lines_only_is_empty(self, block):
        assert cf.is_empty_block(block) is True

    @pytest.mark.parametrize("block", [["### Fixed"], ["", "- a bullet", ""], ["  indented"]])
    def test_any_content_at_all_is_not_empty(self, block):
        assert cf.is_empty_block(block) is False

    def test_the_post_rotation_state_is_empty(self):
        """A release rotation leaves the section as exactly one blank line."""
        lines = ["## [Unreleased]", "", "## [2026.8.0] - 2026-08-20", "", "### Fixed", "", "- one"]
        heading, end = cf.unreleased_span(lines)
        assert cf.is_empty_block(lines[heading + 1 : end]) is True

    def test_a_populated_block_is_not_empty(self):
        lines = ["## [Unreleased]", "", "### Fixed", "", "- one", "", "## [2026.8.0] - 2026-08-20"]
        heading, end = cf.unreleased_span(lines)
        assert cf.is_empty_block(lines[heading + 1 : end]) is False


class TestRenderBullet:
    """The bullet is what ships, so its shape is pinned line by line.

    The shapes below are the ones `CHANGELOG.md` already contains: a one-line
    bullet, a hand-wrapped one, a lead-in with sub-bullets, and a bullet with a
    fenced block inside it (modelled on the `osprey profile new` entry under
    `## [2026.8.0]`). Each is checked as a whole list rather than by substring —
    a stray blank line or a lost indent is exactly the failure that would
    otherwise reach the changelog unnoticed.
    """

    @staticmethod
    def make(tmp_path, name: str, body: str) -> cf.Fragment:
        """Load a real fragment, so the ref comes from the name the fold sees."""
        return cf.load_fragment(write(tmp_path, name, body))

    @pytest.mark.parametrize(
        ("name", "body", "bullet"),
        [
            pytest.param(
                "745.fixed.md",
                "The gate no longer double-counts.\n",
                "- The gate no longer double-counts. (#745)",
                id="single-line-bullet-carries-its-ref",
            ),
            pytest.param(
                "745.changed.md",
                "**Breaking change:** the flag is gone.\n",
                "- **Breaking change:** the flag is gone. (#745)",
                id="bold-opener-rendered-as-written",
            ),
            pytest.param(
                "745-gate.fixed.md",
                "One of several fixes for the wave.\n",
                "- One of several fixes for the wave. (#745)",
                id="issue-and-slug-name-still-appends-the-issue",
            ),
        ],
    )
    def test_a_one_line_fragment_renders_as_one_bullet_ending_with_its_ref(
        self, tmp_path, name, body, bullet
    ):
        frag = self.make(tmp_path, name, body)
        assert cf.render_bullet(frag) == [bullet]

    def test_a_hand_wrapped_bullet_indents_the_continuation_and_ends_with_the_ref(self, tmp_path):
        body = "Changelog entries now live in one small file per change instead of\nthe shared section.\n"
        frag = self.make(tmp_path, "745.changed.md", body)
        assert cf.render_bullet(frag) == [
            "- Changelog entries now live in one small file per change instead of",
            "  the shared section. (#745)",
        ]

    def test_a_lead_in_with_sub_bullets_puts_the_ref_on_the_lead_in(self, tmp_path):
        body = (
            "The gate now checks two things before a pull request can\n"
            "merge.\n"
            "\n"
            "- a fragment exists for the change\n"
            "- nobody wrote a bullet into the block by hand\n"
        )
        frag = self.make(tmp_path, "745.added.md", body)
        assert cf.render_bullet(frag) == [
            "- The gate now checks two things before a pull request can",
            "  merge. (#745)",
            "",
            "  - a fragment exists for the change",
            "  - nobody wrote a bullet into the block by hand",
        ]

    def test_a_blank_line_renders_as_an_empty_line(self, tmp_path):
        """Not two spaces — trailing whitespace is somebody's diff noise later."""
        frag = self.make(tmp_path, "745.added.md", "Lead-in.\n\n- one\n")
        assert cf.render_bullet(frag)[1] == ""

    def test_a_fenced_block_survives_apart_from_the_indent(self, tmp_path):
        body = (
            "`osprey build --emit-profile` is gone, with no alias — the build command\n"
            "builds projects, and profile authoring now has its own verb. Materialize a\n"
            "profile directory with:\n"
            "\n"
            "```\n"
            "osprey profile new DIR --preset X\n"
            "```\n"
            "\n"
            "It writes everything the flag wrote, plus the preset's `data/` tree.\n"
        )
        frag = self.make(tmp_path, "745.removed.md", body)
        assert cf.render_bullet(frag) == [
            "- `osprey build --emit-profile` is gone, with no alias — the build command",
            "  builds projects, and profile authoring now has its own verb. Materialize a",
            "  profile directory with: (#745)",
            "",
            "  ```",
            "  osprey profile new DIR --preset X",
            "  ```",
            "",
            "  It writes everything the flag wrote, plus the preset's `data/` tree.",
        ]

    def test_the_fence_body_is_copied_byte_for_byte(self, tmp_path):
        """Whatever is inside the fence is content, not prose to be reflowed."""
        body = "Run it with:\n\n```\n  osprey up --detach   # two leading spaces stay\n```\n"
        frag = self.make(tmp_path, "gate.added.md", body)
        assert cf.render_bullet(frag)[3] == "    osprey up --detach   # two leading spaces stay"

    def test_a_bold_continuation_line_does_not_end_the_paragraph(self, tmp_path):
        """`**` is not a list marker, so the ref still lands on the wrapped line."""
        body = "A wrapped sentence that continues with\n**emphasis** and keeps going.\n"
        frag = self.make(tmp_path, "745.changed.md", body)
        assert cf.render_bullet(frag) == [
            "- A wrapped sentence that continues with",
            "  **emphasis** and keeps going. (#745)",
        ]

    def test_a_slug_name_appends_nothing(self, tmp_path):
        frag = self.make(tmp_path, "gate.fixed.md", "A change with no issue behind it.\n")
        assert frag.ref is None
        assert cf.render_bullet(frag) == ["- A change with no issue behind it."]

    def test_a_slug_fragment_keeps_its_hand_written_refs(self, tmp_path):
        """The text supplies what the name cannot — verbatim, and only once."""
        body = "Seven issues from the wave landed together. (#735, #737)\n"
        frag = self.make(tmp_path, "gate.fixed.md", body)
        assert cf.render_bullet(frag) == [
            "- Seven issues from the wave landed together. (#735, #737)"
        ]

    def test_an_internal_fragment_is_never_rendered(self, tmp_path):
        frag = self.make(tmp_path, "745.internal.md", "Refactored the loader; nobody sees this.\n")
        with pytest.raises(cf.FragmentError) as excinfo:
            cf.render_bullet(frag)
        message = str(excinfo.value)
        assert message.startswith("745.internal.md: ")
        assert "renders nothing" in message

    def test_rendering_does_not_touch_the_fragment(self, tmp_path):
        """The ref is appended to a copy — `apply` may not mutate what it loaded."""
        frag = self.make(tmp_path, "745.fixed.md", "The gate no longer double-counts.\n")
        cf.render_bullet(frag)
        assert frag.lines == ("The gate no longer double-counts.",)


class TestApplyFragments:
    """The fold rewrites one section of a file nobody wants to re-read by hand.

    `CHANGELOG.md` is 6000 lines old and every release below `## [Unreleased]`
    is history, so the whole result is asserted rather than sampled: the
    interesting failures are a blank line gained or lost, a bullet landing
    under a released heading, and an existing heading being quietly moved.
    """

    CHANGELOG = (
        "# Changelog\n"
        "\n"
        "## [Unreleased]\n"
        "\n"
        "### Changed\n"
        "\n"
        "- an entry that was already here\n"
        "\n"
        "## [2026.8.0] - 2026-08-20\n"
        "\n"
        "### Fixed\n"
        "\n"
        "- something in the last release\n"
    )

    @staticmethod
    def make(tmp_path, name: str, body: str) -> cf.Fragment:
        """Load a real fragment, so the ref and body come from the file itself."""
        return cf.load_fragment(write(tmp_path, name, body))

    def test_a_bullet_goes_under_an_existing_heading(self, tmp_path):
        frag = self.make(tmp_path, "745.changed.md", "The fold writes the bullet.\n")
        new_text, report = cf.apply_fragments(self.CHANGELOG, [frag])
        assert new_text == (
            "# Changelog\n"
            "\n"
            "## [Unreleased]\n"
            "\n"
            "### Changed\n"
            "\n"
            "- The fold writes the bullet. (#745)\n"
            "- an entry that was already here\n"
            "\n"
            "## [2026.8.0] - 2026-08-20\n"
            "\n"
            "### Fixed\n"
            "\n"
            "- something in the last release\n"
        )
        assert report == ["changelog.d/745.changed.md -> ### Changed (#745)"]

    def test_a_missing_heading_is_created_at_the_top_of_the_block(self, tmp_path):
        frag = self.make(tmp_path, "745.added.md", "A new capability.\n")
        new_text, report = cf.apply_fragments(self.CHANGELOG, [frag])
        assert new_text == (
            "# Changelog\n"
            "\n"
            "## [Unreleased]\n"
            "\n"
            "### Added\n"
            "\n"
            "- A new capability. (#745)\n"
            "\n"
            "### Changed\n"
            "\n"
            "- an entry that was already here\n"
            "\n"
            "## [2026.8.0] - 2026-08-20\n"
            "\n"
            "### Fixed\n"
            "\n"
            "- something in the last release\n"
        )
        assert report == ["changelog.d/745.added.md -> ### Added (#745)"]

    def test_created_headings_go_above_an_existing_one_that_is_never_moved(self, tmp_path):
        """`### Changed` stays where it is, so the block ends up Added, Fixed, Changed.

        Keep-a-Changelog order applies to headings this run creates. Reordering
        what is already in the file would turn one release's fold into a diff
        across the whole section.
        """
        frags = [
            self.make(tmp_path, "745.added.md", "A new capability.\n"),
            self.make(tmp_path, "746.changed.md", "Different behaviour.\n"),
            self.make(tmp_path, "747.fixed.md", "A bug.\n"),
        ]
        new_text, report = cf.apply_fragments(self.CHANGELOG, frags)
        assert new_text == (
            "# Changelog\n"
            "\n"
            "## [Unreleased]\n"
            "\n"
            "### Added\n"
            "\n"
            "- A new capability. (#745)\n"
            "\n"
            "### Fixed\n"
            "\n"
            "- A bug. (#747)\n"
            "\n"
            "### Changed\n"
            "\n"
            "- Different behaviour. (#746)\n"
            "- an entry that was already here\n"
            "\n"
            "## [2026.8.0] - 2026-08-20\n"
            "\n"
            "### Fixed\n"
            "\n"
            "- something in the last release\n"
        )
        assert report == [
            "changelog.d/745.added.md -> ### Added (#745)",
            "changelog.d/746.changed.md -> ### Changed (#746)",
            "changelog.d/747.fixed.md -> ### Fixed (#747)",
        ]

    def test_a_heading_far_down_the_block_still_receives_its_own_bullet(self, tmp_path):
        text = (
            "## [Unreleased]\n"
            "\n"
            "### Added\n"
            "\n"
            "- one\n"
            "\n"
            "### Changed\n"
            "\n"
            "- two\n"
            "\n"
            "### Security\n"
            "\n"
            "- three\n"
            "\n"
            "## [2026.8.0] - 2026-08-20\n"
        )
        frag = self.make(tmp_path, "745.security.md", "A hardening change.\n")
        new_text, _ = cf.apply_fragments(text, [frag])
        assert new_text == (
            "## [Unreleased]\n"
            "\n"
            "### Added\n"
            "\n"
            "- one\n"
            "\n"
            "### Changed\n"
            "\n"
            "- two\n"
            "\n"
            "### Security\n"
            "\n"
            "- A hardening change. (#745)\n"
            "- three\n"
            "\n"
            "## [2026.8.0] - 2026-08-20\n"
        )

    def test_a_released_section_with_the_same_heading_is_byte_identical(self, tmp_path):
        """The search is confined to the block — history is not editable."""
        frag = self.make(tmp_path, "745.fixed.md", "A bug.\n")
        new_text, _ = cf.apply_fragments(self.CHANGELOG, [frag])
        tail = "## [2026.8.0] - 2026-08-20\n\n### Fixed\n\n- something in the last release\n"
        assert new_text.endswith(tail)
        assert new_text.count("### Fixed") == 2
        assert "- A bug. (#745)" in new_text.split("## [2026.8.0]")[0]

    def test_the_first_of_several_duplicate_headings_wins(self, tmp_path):
        text = "## [Unreleased]\n"
        for ordinal in ("first", "second", "third", "fourth", "fifth"):
            text += f"\n### Fixed\n\n- the {ordinal} block\n"
        text += "\n## [2026.8.0] - 2026-08-20\n"
        frag = self.make(tmp_path, "745.fixed.md", "A bug.\n")
        new_text, _ = cf.apply_fragments(text, [frag])
        assert new_text.count("### Fixed") == 5
        assert "### Fixed\n\n- A bug. (#745)\n- the first block\n" in new_text
        assert "- the second block" in new_text

    def test_an_empty_unreleased_section_gains_headings_without_double_blanks(self, tmp_path):
        """The post-rotation state is exactly one blank line; the fold reuses it."""
        text = (
            "# Changelog\n\n## [Unreleased]\n\n## [2026.8.0] - 2026-08-20\n\n### Fixed\n\n- old\n"
        )
        frags = [
            self.make(tmp_path, "745.added.md", "A new capability.\n"),
            self.make(tmp_path, "746.fixed.md", "A bug.\n"),
        ]
        new_text, _ = cf.apply_fragments(text, frags)
        assert new_text == (
            "# Changelog\n"
            "\n"
            "## [Unreleased]\n"
            "\n"
            "### Added\n"
            "\n"
            "- A new capability. (#745)\n"
            "\n"
            "### Fixed\n"
            "\n"
            "- A bug. (#746)\n"
            "\n"
            "## [2026.8.0] - 2026-08-20\n"
            "\n"
            "### Fixed\n"
            "\n"
            "- old\n"
        )
        assert "\n\n\n" not in new_text

    def test_an_unreleased_section_at_the_end_of_the_file_is_folded(self, tmp_path):
        """Nothing follows the block, so the fold supplies the blank line itself."""
        frag = self.make(tmp_path, "745.fixed.md", "A bug.\n")
        new_text, _ = cf.apply_fragments("# Changelog\n\n## [Unreleased]\n", [frag])
        assert new_text == "# Changelog\n\n## [Unreleased]\n\n### Fixed\n\n- A bug. (#745)\n"

    def test_a_heading_with_no_blank_line_after_it_gets_one(self, tmp_path):
        text = "## [Unreleased]\n### Fixed\n- an entry that was already here\n"
        frag = self.make(tmp_path, "745.fixed.md", "A bug.\n")
        new_text, _ = cf.apply_fragments(text, [frag])
        assert new_text == (
            "## [Unreleased]\n### Fixed\n\n- A bug. (#745)\n- an entry that was already here\n"
        )

    def test_an_internal_fragment_renders_nothing_and_creates_no_heading(self, tmp_path):
        frag = self.make(tmp_path, "745.internal.md", "Refactored the loader.\n")
        new_text, report = cf.apply_fragments(self.CHANGELOG, [frag])
        assert new_text == self.CHANGELOG
        assert report == ["changelog.d/745.internal.md -> internal, not rendered"]

    def test_an_internal_fragment_is_reported_alongside_the_rendered_ones(self, tmp_path):
        frags = [
            self.make(tmp_path, "745.internal.md", "Refactored the loader.\n"),
            self.make(tmp_path, "746.changed.md", "Different behaviour.\n"),
        ]
        new_text, report = cf.apply_fragments(self.CHANGELOG, frags)
        assert "Refactored the loader" not in new_text
        assert report == [
            "changelog.d/746.changed.md -> ### Changed (#746)",
            "changelog.d/745.internal.md -> internal, not rendered",
        ]

    def test_a_slug_fragment_is_reported_without_a_ref(self, tmp_path):
        frag = self.make(tmp_path, "gate.changed.md", "Something with no issue behind it.\n")
        _, report = cf.apply_fragments(self.CHANGELOG, [frag])
        assert report == ["changelog.d/gate.changed.md -> ### Changed"]

    def test_an_empty_fragment_list_changes_nothing(self):
        assert cf.apply_fragments(self.CHANGELOG, []) == (self.CHANGELOG, [])

    def test_a_changelog_without_the_unreleased_heading_raises(self, tmp_path):
        frag = self.make(tmp_path, "745.fixed.md", "A bug.\n")
        with pytest.raises(cf.FragmentError) as excinfo:
            cf.apply_fragments("# Changelog\n\n## [2026.8.0] - 2026-08-20\n", [frag])
        assert "no ## [Unreleased] heading" in str(excinfo.value)

    def test_bullets_within_a_heading_are_ordered_by_filename(self, tmp_path):
        """A plain string sort — `115` before `745`, digits before letters."""
        frags = [
            self.make(tmp_path, "802.fixed.md", "Third.\n"),
            self.make(tmp_path, "745.fixed.md", "Second.\n"),
            self.make(tmp_path, "gate.fixed.md", "Fourth.\n"),
            self.make(tmp_path, "115.fixed.md", "First.\n"),
        ]
        new_text, report = cf.apply_fragments(self.CHANGELOG, frags)
        assert "### Fixed\n\n- First. (#115)\n- Second. (#745)\n- Third. (#802)\n- Fourth.\n" in (
            new_text
        )
        assert report == [
            "changelog.d/115.fixed.md -> ### Fixed (#115)",
            "changelog.d/745.fixed.md -> ### Fixed (#745)",
            "changelog.d/802.fixed.md -> ### Fixed (#802)",
            "changelog.d/gate.fixed.md -> ### Fixed",
        ]

    def test_a_trailing_newline_does_not_separate_two_bullets(self, tmp_path):
        """`normalize_lines` already trimmed it; the fold must not put it back."""
        frags = [
            self.make(tmp_path, "745.changed.md", "First.\n\n\n"),
            self.make(tmp_path, "746.changed.md", "Second.\n"),
        ]
        new_text, _ = cf.apply_fragments(self.CHANGELOG, frags)
        assert "- First. (#745)\n- Second. (#746)\n- an entry that was already here\n" in new_text

    def test_a_multi_line_body_keeps_its_shape_inside_the_block(self, tmp_path):
        body = "A lead-in that wraps onto\na second line.\n\n- a sub-bullet\n"
        frag = self.make(tmp_path, "745.changed.md", body)
        new_text, _ = cf.apply_fragments(self.CHANGELOG, [frag])
        assert new_text == (
            "# Changelog\n"
            "\n"
            "## [Unreleased]\n"
            "\n"
            "### Changed\n"
            "\n"
            "- A lead-in that wraps onto\n"
            "  a second line. (#745)\n"
            "\n"
            "  - a sub-bullet\n"
            "- an entry that was already here\n"
            "\n"
            "## [2026.8.0] - 2026-08-20\n"
            "\n"
            "### Fixed\n"
            "\n"
            "- something in the last release\n"
        )

    def test_crlf_input_comes_back_as_lf(self, tmp_path):
        frag = self.make(tmp_path, "745.changed.md", "The fold writes the bullet.\n")
        new_text, _ = cf.apply_fragments(self.CHANGELOG.replace("\n", "\r\n"), [frag])
        assert "\r" not in new_text
        assert new_text.endswith("- something in the last release\n")

    EMPTY_HEADING = (
        "# Changelog\n"
        "\n"
        "## [Unreleased]\n"
        "\n"
        "### Fixed\n"
        "\n"
        "## [2026.8.0] - 2026-08-20\n"
        "\n"
        "### Fixed\n"
        "\n"
        "- something in the last release\n"
    )

    def test_a_heading_with_no_bullets_keeps_its_blank_line_below(self, tmp_path):
        """A shape the fold never creates but a hand-edit can leave behind."""
        fragment = self.make(tmp_path, "745.fixed.md", "A bug.\n")
        new_text, _ = cf.apply_fragments(self.EMPTY_HEADING, [fragment])
        assert new_text == (
            "# Changelog\n"
            "\n"
            "## [Unreleased]\n"
            "\n"
            "### Fixed\n"
            "\n"
            "- A bug. (#745)\n"
            "\n"
            "## [2026.8.0] - 2026-08-20\n"
            "\n"
            "### Fixed\n"
            "\n"
            "- something in the last release\n"
        )


class TestNeedsFragment:
    @pytest.mark.parametrize(
        "path",
        [
            "src/osprey/cli/build.py",
            "packages/osprey-edu/pyproject.toml",
            "src/",
            "packages/deep/nested/file.py",
            "plugins/osprey/skills/contribute/SKILL.md",
        ],
    )
    def test_a_path_under_a_gated_directory_needs_one(self, path):
        assert cf.needs_fragment([path]) is True

    @pytest.mark.parametrize(
        "path",
        [
            "srcs/x.py",  # the prefix is a directory, not a string
            "docs/source/x.rst",  # `source` is not `src/`
            "src",  # the directory itself, unslashed
            "packages",
            "tests/src/x.py",  # gated only at the repo root
            "CHANGELOG.md",
        ],
    )
    def test_a_path_outside_them_does_not(self, path):
        assert cf.needs_fragment([path]) is False

    def test_one_gated_path_among_many_is_enough(self):
        assert cf.needs_fragment(["docs/a.rst", "tests/b.py", "src/c.py"]) is True

    def test_an_empty_diff_needs_nothing(self):
        assert cf.needs_fragment([]) is False

    @pytest.mark.parametrize("path", cf.RELEASE_LISTED)
    def test_a_manifest_the_release_lists_needs_none(self, path):
        assert path.startswith(cf.GATED_PREFIXES)
        assert cf.needs_fragment([path]) is False

    def test_a_manifest_the_release_lists_does_not_excuse_the_file_beside_it(self):
        beside = "src/osprey/apps/js_check/vitest.config.js"
        assert cf.needs_fragment([*cf.RELEASE_LISTED, beside]) is True


class TestGateFailures:
    """The three PR-shape rules, exercised without a git repository.

    Every case is a diff shape the gate will actually meet: a normal PR, a
    correction PR, the release PR's own rotation. The messages are pinned by
    substring rather than in full — they are prose meant for a human who is
    already stuck, and the parts that matter are the ones that tell them what
    to do next.
    """

    EXISTING = "\n### Fixed\n\n- an entry that was already here\n\n"
    EMPTY = "\n"

    @staticmethod
    def changelog(block: str) -> str:
        """A changelog whose ``[Unreleased]`` block is exactly *block*."""
        return (
            "# Changelog\n"
            "\n"
            "## [Unreleased]\n"
            f"{block}"
            "## [2026.8.0] - 2026-08-20\n"
            "\n"
            "### Fixed\n"
            "\n"
            "- something in the last release\n"
        )

    @staticmethod
    def rotated() -> str:
        """The head of a release PR: `[Unreleased]` emptied INTO a new section.

        This is the shape the deletion exemption keys on. An empty block by
        itself is the steady state of every PR once fragments carry the
        changelog, so what marks the release is the dated heading it cuts.
        """
        return (
            "# Changelog\n"
            "\n"
            "## [Unreleased]\n"
            "\n"
            "## [2026.9.0] - 2026-09-01\n"
            "\n"
            "### Fixed\n"
            "\n"
            "- an entry that was already here\n"
            "\n"
            "## [2026.8.0] - 2026-08-20\n"
            "\n"
            "### Fixed\n"
            "\n"
            "- something in the last release\n"
        )

    # ---- rule 3: a gated change needs a fragment -------------------------

    def test_a_gated_change_with_a_fragment_passes(self):
        text = self.changelog(self.EXISTING)
        failures, ok_lines = cf.gate_failures(
            ["src/osprey/cli/build.py", "changelog.d/745.fixed.md"],
            ["changelog.d/745.fixed.md"],
            [],
            text,
            text,
        )
        assert failures == []
        assert ok_lines == [
            "✓ changelog gate: changelog.d/745.fixed.md added for 1 changed file(s) "
            "under src/, packages/, plugins/",
            "✓ [Unreleased]: untouched",
        ]

    def test_a_gated_change_without_a_fragment_fails(self):
        text = self.changelog(self.EXISTING)
        failures, ok_lines = cf.gate_failures(["src/osprey/cli/build.py"], [], [], text, text)
        assert len(failures) == 1
        message = failures[0]
        assert "src/osprey/cli/build.py" in message
        assert "changelog.d/<name>.<type>.md" in message
        for type_ in cf.TYPES:
            assert type_ in message
        assert "the gate reads committed history unless run with --worktree" in message
        assert ok_lines == ["✓ [Unreleased]: untouched"]

    def test_the_failure_lists_five_paths_and_counts_the_rest(self):
        text = self.changelog(self.EXISTING)
        changed = [f"src/osprey/mod{index}.py" for index in range(8)]
        failures, _ = cf.gate_failures(changed, [], [], text, text)
        message = failures[0]
        assert "8 changed file(s)" in message
        for path in changed[:5]:
            assert path in message
        assert changed[5] not in message
        assert "+3 more" in message

    def test_a_pre_existing_fragment_does_not_satisfy_the_gate(self):
        """The fragment has to be *added* by this PR, not merely present."""
        text = self.changelog(self.EXISTING)
        failures, _ = cf.gate_failures(["src/osprey/a.py"], [], [], text, text)
        assert len(failures) == 1
        assert "no changelog fragment" in failures[0]

    def test_a_modified_fragment_does_not_satisfy_the_gate(self):
        text = self.changelog(self.EXISTING)
        failures, _ = cf.gate_failures(
            ["src/osprey/a.py", "changelog.d/745.fixed.md"], [], [], text, text
        )
        assert len(failures) == 1

    @pytest.mark.parametrize(
        "added",
        [
            ["changelog.d/745.Fixed.md"],  # the type is lower-case only
            ["changelog.d/README.md"],  # never a fragment
            ["changelog.d/sub/745.fixed.md"],  # the directory is flat
            ["changelog.doc/745.fixed.md"],  # a different directory
            ["745.fixed.md"],  # not in changelog.d/ at all
        ],
    )
    def test_an_added_file_that_is_not_a_fragment_does_not_satisfy_the_gate(self, added):
        text = self.changelog(self.EXISTING)
        failures, _ = cf.gate_failures(["src/osprey/a.py"], added, [], text, text)
        assert len(failures) == 1
        assert "no changelog fragment" in failures[0]

    @pytest.mark.parametrize(
        ("added", "ok_prefix"),
        [
            # Rule 3 asks only that the *name* be a fragment name.
            #
            # `745.tweaked.md` matches the grammar, so the gate stops complaining
            # about a missing fragment — and `validate_dir` fails the same run with
            # the vocabulary, which is the message the contributor needs. Checking
            # the type here as well would print two failures for one typo.
            pytest.param(
                "changelog.d/745.tweaked.md",
                "✓ changelog gate: changelog.d/745.tweaked.md added",
                id="unknown-type-left-to-the-validator",
            ),
            # A refactor passes honestly instead of inventing a user-facing sentence.
            pytest.param(
                "changelog.d/745.internal.md",
                "✓ changelog gate: changelog.d/745.internal.md added",
                id="internal-fragment",
            ),
        ],
    )
    def test_an_added_fragment_satisfies_the_gate_whatever_its_type(self, added, ok_prefix):
        text = self.changelog(self.EXISTING)
        failures, ok_lines = cf.gate_failures(["src/osprey/a.py"], [added], [], text, text)
        assert failures == []
        assert ok_lines[0].startswith(ok_prefix)

    def test_the_ok_line_names_the_first_fragment_in_filename_order(self):
        text = self.changelog(self.EXISTING)
        _, ok_lines = cf.gate_failures(
            ["src/a.py", "packages/b.py"],
            ["changelog.d/746.added.md", "changelog.d/115.fixed.md"],
            [],
            text,
            text,
        )
        assert ok_lines[0] == (
            "✓ changelog gate: changelog.d/115.fixed.md added for 2 changed file(s) "
            "under src/, packages/, plugins/"
        )

    def test_no_gated_change_requires_no_fragment(self):
        text = self.changelog(self.EXISTING)
        failures, ok_lines = cf.gate_failures(
            ["docs/source/index.rst", "tests/a.py"], [], [], text, text
        )
        assert failures == []
        assert ok_lines == [
            "✓ changelog gate: no src/ or packages/ or plugins/ changes — no fragment required",
            "✓ [Unreleased]: untouched",
        ]

    # ---- rule 4: nobody writes [Unreleased] by hand -----------------------

    def test_a_hand_written_bullet_fails(self):
        base = self.changelog(self.EXISTING)
        head = self.changelog(
            "\n### Fixed\n\n- a bullet added by hand\n- an entry that was already here\n\n"
        )
        failures, _ = cf.gate_failures(
            ["src/osprey/a.py", "CHANGELOG.md"],
            ["changelog.d/745.fixed.md"],
            [],
            head,
            base,
        )
        assert len(failures) == 1
        assert "adds to ## [Unreleased] by hand" in failures[0]
        assert "changelog.d/<name>.<type>.md" in failures[0]
        assert "CHANGELOG-only PR" in failures[0]

    def test_an_edit_outside_the_block_passes(self):
        """The preamble sentence this feature adds is outside the block."""
        base = self.changelog(self.EXISTING)
        head = base.replace("# Changelog\n", "# Changelog\n\nFragments live in changelog.d/.\n")
        failures, ok_lines = cf.gate_failures(
            ["src/osprey/a.py", "CHANGELOG.md"],
            ["changelog.d/745.fixed.md"],
            [],
            head,
            base,
        )
        assert failures == []
        assert ok_lines[1] == "✓ [Unreleased]: untouched"

    def test_a_head_without_the_heading_fails(self):
        base = self.changelog(self.EXISTING)
        head = "# Changelog\n\n## [2026.8.0] - 2026-08-20\n\n- something\n"
        failures, ok_lines = cf.gate_failures(["docs/a.rst"], [], [], head, base)
        assert len(failures) == 1
        assert "## [Unreleased]" in failures[0]
        assert not any("[Unreleased]:" in line for line in ok_lines)

    def test_an_emptied_block_is_the_release_rotation(self):
        base = self.changelog(self.EXISTING)
        head = self.rotated()
        failures, ok_lines = cf.gate_failures(["CHANGELOG.md"], [], [], head, base)
        assert failures == []
        assert ok_lines[1] == "✓ [Unreleased]: empty (rotation)"

    def test_emptying_the_block_without_cutting_a_release_is_not_a_rotation(self):
        """An empty block alone proves nothing — every PR has one between releases."""
        base = self.changelog(self.EXISTING)
        head = self.changelog(self.EMPTY)
        failures, _ = cf.gate_failures(
            ["CHANGELOG.md", "src/osprey/a.py"],
            ["changelog.d/745.fixed.md"],
            [],
            head,
            base,
        )
        assert len(failures) == 1
        assert "adds to ## [Unreleased] by hand" in failures[0]

    @pytest.mark.parametrize(
        "head_body",
        [
            pytest.param(
                "\n### Fixed\n\n- an entry that was already here, reworded\n\n", id="correction"
            ),
            pytest.param("\n### Fixed\n\n", id="removal"),
            # Named residual: a correction-shaped edit the bullet count cannot tell apart.
            pytest.param(
                "\n### Fixed\n\n- an entirely different entry\n\n",
                id="delete-one-add-one",
            ),
        ],
    )
    def test_a_changelog_only_edit_that_adds_no_bullet_passes(self, head_body):
        base = self.changelog(self.EXISTING)
        head = self.changelog(head_body)
        failures, ok_lines = cf.gate_failures(["CHANGELOG.md"], [], [], head, base)
        assert failures == []
        assert ok_lines[1] == "✓ [Unreleased]: changelog-only correction"

    def test_a_changelog_only_addition_fails(self):
        base = self.changelog(self.EXISTING)
        head = self.changelog("\n### Fixed\n\n- an entry that was already here\n- a new one\n\n")
        failures, _ = cf.gate_failures(["CHANGELOG.md"], [], [], head, base)
        assert len(failures) == 1
        assert "adds to ## [Unreleased] by hand" in failures[0]

    def test_a_correction_alongside_another_file_fails(self):
        """The exemption is for a CHANGELOG-only PR, and nothing else."""
        base = self.changelog(self.EXISTING)
        head = self.changelog("\n### Fixed\n\n- an entry that was already here, reworded\n\n")
        failures, _ = cf.gate_failures(
            ["CHANGELOG.md", "src/osprey/a.py"],
            ["changelog.d/745.fixed.md"],
            [],
            head,
            base,
        )
        assert len(failures) == 1
        assert "adds to ## [Unreleased] by hand" in failures[0]

    def test_an_absent_base_changelog_compares_against_an_empty_block(self):
        head = self.changelog(self.EXISTING)
        failures, _ = cf.gate_failures(
            ["src/osprey/a.py"], ["changelog.d/745.fixed.md"], [], head, ""
        )
        assert len(failures) == 1
        assert "adds to ## [Unreleased] by hand" in failures[0]

    def test_an_absent_base_changelog_is_a_new_changelog_not_a_rotation(self):
        """The pull request that creates a tree's changelog releases nothing."""
        head = self.changelog(self.EMPTY)
        failures, ok_lines = cf.gate_failures(["CHANGELOG.md"], [], [], head, "")
        assert failures == []
        assert ok_lines[1] == "✓ [Unreleased]: empty (new changelog)"

    def test_an_absent_base_changelog_does_not_excuse_a_deleted_fragment(self):
        head = self.changelog(self.EMPTY)
        gone = "changelog.d/745.fixed.md"
        failures, _ = cf.gate_failures(["CHANGELOG.md", gone], ["CHANGELOG.md"], [gone], head, "")
        assert len(failures) == 1
        assert "only the release PR's apply removes fragments" in failures[0]

    # ---- rule 5: only the release fold deletes fragments -------------------

    def test_deleting_a_fragment_fails(self):
        text = self.changelog(self.EXISTING)
        failures, _ = cf.gate_failures(
            ["changelog.d/745.fixed.md"], [], ["changelog.d/745.fixed.md"], text, text
        )
        assert len(failures) == 1
        assert "only the release PR's apply removes fragments" in failures[0]
        assert "changelog.d/745.fixed.md" in failures[0]

    def test_deleting_the_readme_is_not_a_fragment_deletion(self):
        text = self.changelog(self.EXISTING)
        failures, _ = cf.gate_failures(
            ["changelog.d/README.md"], [], ["changelog.d/README.md"], text, text
        )
        assert failures == []

    def test_the_release_pr_may_delete_fragments(self):
        base = self.changelog(self.EXISTING)
        head = self.rotated()
        changed = [
            "CHANGELOG.md",
            "RELEASE_NOTES.md",
            "README.md",
            "changelog.d/745.fixed.md",
            "changelog.d/gate.security.md",
        ]
        deleted = ["changelog.d/745.fixed.md", "changelog.d/gate.security.md"]
        failures, ok_lines = cf.gate_failures(changed, [], deleted, head, base)
        assert failures == []
        assert ok_lines == [
            "✓ changelog gate: no src/ or packages/ or plugins/ changes — no fragment required",
            "✓ [Unreleased]: empty (rotation)",
        ]

    def test_an_empty_unreleased_does_not_exempt_a_deletion(self):
        """The steady state, and the one the old head-only predicate let through.

        Once fragments carry the changelog, `[Unreleased]` is empty on every
        PR. A feature PR that also deletes somebody else's fragment must not
        be read as the release.
        """
        text = self.changelog(self.EMPTY)
        failures, ok_lines = cf.gate_failures(
            ["src/osprey/a.py", "changelog.d/745.fixed.md", "changelog.d/other.fixed.md"],
            ["changelog.d/745.fixed.md"],
            ["changelog.d/other.fixed.md"],
            text,
            text,
        )
        assert len(failures) == 1
        assert "only the release PR's apply removes fragments" in failures[0]
        assert "changelog.d/other.fixed.md" in failures[0]
        assert ok_lines[1] == "✓ [Unreleased]: untouched"

    def test_a_retyped_fragment_is_not_a_deletion(self):
        """Changing a fragment's type renames it; the entry itself is kept.

        The diff is read without rename detection, so the retype arrives as
        one added and one deleted path. Pairing them by name is what keeps
        rule 3 from asking for a fragment nobody removed.
        """
        text = self.changelog(self.EMPTY)
        failures, ok_lines = cf.gate_failures(
            [
                "src/osprey/a.py",
                "changelog.d/745.fixed.md",
                "changelog.d/lock.changed.md",
                "changelog.d/lock.internal.md",
            ],
            ["changelog.d/745.fixed.md", "changelog.d/lock.internal.md"],
            ["changelog.d/lock.changed.md"],
            text,
            text,
        )
        assert failures == []
        assert ok_lines[0] == (
            "✓ changelog gate: changelog.d/745.fixed.md added for 1 changed file(s) under "
            "src/, packages/, plugins/"
        )
        assert "✓ 1 fragment(s) retyped: changelog.d/lock.changed.md → lock.internal.md" in ok_lines

    def test_a_retype_does_not_satisfy_the_fragment_requirement(self):
        """Retyping somebody else's fragment adds no entry for this change."""
        text = self.changelog(self.EMPTY)
        failures, _ = cf.gate_failures(
            ["src/osprey/a.py", "changelog.d/lock.changed.md", "changelog.d/lock.internal.md"],
            ["changelog.d/lock.internal.md"],
            ["changelog.d/lock.changed.md"],
            text,
            text,
        )
        assert len(failures) == 1
        assert failures[0].startswith("no changelog fragment for 1 changed file(s)")

    def test_the_release_pr_passes_when_the_base_block_is_already_empty(self):
        """The release cut from the steady state: both blocks empty, one new section."""
        base = self.changelog(self.EMPTY)
        head = self.rotated()
        deleted = ["changelog.d/745.fixed.md", "changelog.d/gate.security.md"]
        failures, ok_lines = cf.gate_failures(["CHANGELOG.md", *deleted], [], deleted, head, base)
        assert failures == []
        # The blocks are byte-identical, so rule 4 says "untouched" — but the
        # new release heading is what lets rule 5 through.
        assert ok_lines[1] == "✓ [Unreleased]: untouched"

    def test_all_three_rules_can_fail_at_once(self):
        base = self.changelog(self.EXISTING)
        head = self.changelog(
            "\n### Fixed\n\n- a bullet added by hand\n- an entry that was already here\n\n"
        )
        failures, _ = cf.gate_failures(
            ["src/osprey/a.py", "CHANGELOG.md", "changelog.d/745.fixed.md"],
            [],
            ["changelog.d/745.fixed.md"],
            head,
            base,
        )
        assert len(failures) == 3
        assert "no changelog fragment" in failures[0]
        assert "adds to ## [Unreleased] by hand" in failures[1]
        assert "only the release PR's apply removes fragments" in failures[2]

    # ---- rule 3: a commit may retire a fragment it supersedes ------------

    def test_a_deleted_fragment_named_by_a_trailer_is_retired(self):
        text = self.changelog(self.EMPTY)
        deleted = ["changelog.d/old.fixed.md", "changelog.d/745.changed.md"]
        failures, ok_lines = cf.gate_failures(
            ["docs/a.rst", *deleted],
            [],
            deleted,
            text,
            text,
            retired={"old.fixed.md", "745.changed.md"},
        )
        assert failures == []
        assert ok_lines[-1] == (
            "✓ 2 fragment(s) retired by a Retires-fragment trailer: "
            "changelog.d/old.fixed.md, changelog.d/745.changed.md"
        )

    def test_a_deleted_fragment_without_a_trailer_is_still_an_error(self):
        """Retiring one fragment does not excuse the deletion of another."""
        text = self.changelog(self.EMPTY)
        deleted = ["changelog.d/old.fixed.md", "changelog.d/other.fixed.md"]
        failures, _ = cf.gate_failures(
            ["docs/a.rst", *deleted], [], deleted, text, text, retired={"old.fixed.md"}
        )
        assert len(failures) == 1
        assert failures[0].startswith(
            "1 fragment(s) deleted — only the release PR's apply removes fragments"
        )
        assert "changelog.d/other.fixed.md" in failures[0]
        assert "changelog.d/old.fixed.md" not in failures[0]
        assert "Retires-fragment: <file name>" in failures[0]

    def test_a_trailer_naming_a_fragment_that_still_exists_changes_nothing(self):
        text = self.changelog(self.EMPTY)
        failures, ok_lines = cf.gate_failures(
            ["src/osprey/a.py", "changelog.d/745.fixed.md"],
            ["changelog.d/745.fixed.md"],
            [],
            text,
            text,
            retired={"745.fixed.md", "kept.fixed.md"},
        )
        assert failures == []
        assert not any("retired" in line for line in ok_lines)

    def test_a_trailer_must_name_the_file_not_its_path(self):
        """The trailer names the file inside changelog.d/, and nothing else matches."""
        text = self.changelog(self.EMPTY)
        deleted = ["changelog.d/old.fixed.md"]
        failures, _ = cf.gate_failures(
            deleted, [], deleted, text, text, retired={"changelog.d/old.fixed.md", "old"}
        )
        assert len(failures) == 1
        assert "1 fragment(s) deleted" in failures[0]


class TestRetiredFragments:
    """Reading ``Retires-fragment:`` trailers out of the range's commit messages."""

    def test_every_trailer_names_one_fragment(self):
        messages = (
            "refactor(x)!: remove a component\n"
            "\n"
            "Body text.\n"
            "\n"
            "Retires-fragment: old.fixed.md\n"
            "Retires-fragment:   745-gate.changed.md  \n"
            "\n"
            "feat(y): another commit\n"
            "\n"
            "Retires-fragment: other.fixed.md\n"
        )
        assert cf.retired_fragments(messages) == {
            "old.fixed.md",
            "745-gate.changed.md",
            "other.fixed.md",
        }

    def test_a_sentence_that_mentions_the_trailer_retires_nothing(self):
        messages = (
            "docs: explain how to write Retires-fragment: old.fixed.md in a message\n"
            "  Retires-fragment: indented.fixed.md\n"
            "Retires-fragment: two.fixed.md three.fixed.md\n"
            "retires-fragment: lower.fixed.md\n"
        )
        assert cf.retired_fragments(messages) == set()


class TestNewestReleaseSpan:
    """Which section the top-up shape compares, and what it is called."""

    FILE = [
        "# Changelog",
        "",
        "## [Unreleased]",
        "",
        "## [2026.9.0b3] - 2026-09-15",
        "",
        "- the newest release",
        "",
        "## [2026.8.0] - 2026-08-20",
        "",
        "- the one before it",
    ]

    def test_the_newest_release_is_the_first_dated_section(self):
        assert cf.newest_release_span(self.FILE) == (4, 8, "2026.9.0b3")

    def test_unreleased_is_never_the_newest_release(self):
        """It is a `## [` heading too, and it is the one section this skips."""
        heading, _, version = cf.newest_release_span(self.FILE)
        assert self.FILE[heading] == "## [2026.9.0b3] - 2026-09-15"
        assert version == "2026.9.0b3"

    def test_the_last_section_runs_to_the_end_of_the_file(self):
        assert cf.newest_release_span(self.FILE[:8]) == (4, 8, "2026.9.0b3")

    def test_a_heading_without_a_date_still_names_its_version(self):
        assert cf.newest_release_span(["## [Unreleased]", "## [2026.9.0]"]) == (1, 2, "2026.9.0")

    @pytest.mark.parametrize("lines", [[], ["# Changelog"], ["## [Unreleased]", "", "- a bullet"]])
    def test_a_file_with_no_released_section_is_none(self, lines):
        assert cf.newest_release_span(lines) is None


class TestPreTagTopup:
    """Rule 3's second shape: a fold into a release section with no tag yet.

    The release rotates `[Unreleased]` into a dated section and merges; the tag
    is cut afterwards. Fragments that land in between belong in that section —
    it is the list of what the tag will contain — so folding them in is the
    correction, and the only place they can go.
    """

    BEFORE = "- an entry the release notes already carried\n"
    AFTER = (
        "- an entry the release notes already carried\n"
        "- the queue panel stops offering Start on a state it does not know\n"
        "- the service trusts the site's certificate authority\n"
    )
    DELETED = [
        "changelog.d/queue-unfamiliar-state.fixed.md",
        "changelog.d/service-site-ca.fixed.md",
        "changelog.d/lazy-export-maps.internal.md",
    ]
    CHANGED = ["CHANGELOG.md", *DELETED]
    OK_LINE = "✓ pre-tag top-up: 3 fragment(s) folded into ## [2026.9.0b3] (untagged)"

    @staticmethod
    def changelog(entries: str, unreleased: str = "\n") -> str:
        """A changelog whose newest release section holds exactly *entries*."""
        return (
            "# Changelog\n"
            "\n"
            "## [Unreleased]\n"
            f"{unreleased}"
            "## [2026.9.0b3] - 2026-09-15\n"
            "\n"
            "### Fixed\n"
            "\n"
            f"{entries}"
            "\n"
            "## [2026.8.0] - 2026-08-20\n"
            "\n"
            "### Fixed\n"
            "\n"
            "- something in the last release\n"
        )

    @staticmethod
    def untagged(version: str) -> bool:
        return False

    @staticmethod
    def already_tagged(version: str) -> bool:
        return True

    @staticmethod
    def unreachable(version: str) -> bool:
        raise cf.ProbeError(
            f"git ls-remote --tags origin refs/tags/v{version} failed — "
            f"fatal: could not read from remote repository"
        )

    def gate(self, head: str, base: str, *, changed=None, deleted=None, tagged=None):
        """The gate over one top-up-shaped diff, with the defaults this class uses."""
        return cf.gate_failures(
            list(self.CHANGED if changed is None else changed),
            [],
            list(self.DELETED if deleted is None else deleted),
            head,
            base,
            self.untagged if tagged is None else tagged,
        )

    def test_a_fold_into_an_untagged_release_section_passes(self):
        failures, ok_lines = self.gate(self.changelog(self.AFTER), self.changelog(self.BEFORE))
        assert failures == []
        assert self.OK_LINE in ok_lines

    def test_the_remote_is_asked_about_that_section_s_version(self):
        asked: list[str] = []

        def probe(version: str) -> bool:
            asked.append(version)
            return False

        self.gate(self.changelog(self.AFTER), self.changelog(self.BEFORE), tagged=probe)
        assert asked == ["2026.9.0b3"]

    def test_a_tagged_release_section_is_not_topped_up(self):
        """Once the tag is cut the section is what shipped, and it is closed."""
        failures, _ = self.gate(
            self.changelog(self.AFTER), self.changelog(self.BEFORE), tagged=self.already_tagged
        )
        assert len(failures) == 1
        assert "only the release PR's apply removes fragments" in failures[0]
        assert "whose tag is not cut yet" in failures[0]

    def test_a_remote_that_cannot_answer_refuses_and_says_so(self):
        """Fail closed: an unreachable remote must not read as 'no tag'."""
        failures, _ = self.gate(
            self.changelog(self.AFTER), self.changelog(self.BEFORE), tagged=self.unreachable
        )
        assert len(failures) == 1
        assert "git ls-remote --tags origin refs/tags/v2026.9.0b3 failed" in failures[0]
        assert "could not read from remote repository" in failures[0]

    def test_a_hand_written_bullet_in_unreleased_is_not_a_fold(self):
        failures, _ = self.gate(
            self.changelog(self.AFTER, "\n### Fixed\n\n- written by hand\n\n"),
            self.changelog(self.BEFORE),
        )
        assert len(failures) == 2
        assert "adds to ## [Unreleased] by hand" in failures[0]
        assert "only the release PR's apply removes fragments" in failures[1]

    def test_a_base_whose_unreleased_still_holds_a_bullet_is_not_a_fold(self):
        """The fold writes into the release section; `[Unreleased]` is somebody else's."""
        failures, _ = self.gate(
            self.changelog(self.AFTER),
            self.changelog(self.BEFORE, "\n### Fixed\n\n- an entry nobody folded\n\n"),
        )
        assert len(failures) == 2
        assert "only the release PR's apply removes fragments" in failures[1]

    def test_a_section_that_gained_no_entry_is_not_a_fold(self):
        """Rewording the section while deleting fragments folds nothing in."""
        failures, _ = self.gate(
            self.changelog("- an entry the release notes already carried, reworded\n"),
            self.changelog(self.BEFORE),
        )
        assert len(failures) == 1
        assert "only the release PR's apply removes fragments" in failures[0]

    def test_a_nested_entry_counts_as_a_fold(self):
        """Release notes are written by hand; a folded entry often lands nested."""
        head = self.changelog(f"{self.BEFORE}  - the service trusts the site's authority\n")
        failures, ok_lines = self.gate(head, self.changelog(self.BEFORE))
        assert failures == []
        assert self.OK_LINE in ok_lines

    def test_a_fold_of_internal_fragments_alone_needs_no_new_entry(self):
        """An `internal` fragment renders nothing, so it adds nothing to find."""
        deleted = ["changelog.d/lazy-export-maps.internal.md"]
        failures, ok_lines = self.gate(
            self.changelog(self.BEFORE),
            self.changelog(self.BEFORE),
            changed=["CHANGELOG.md", *deleted],
            deleted=deleted,
        )
        assert failures == []
        assert "✓ pre-tag top-up: 1 fragment(s) folded into ## [2026.9.0b3] (untagged)" in ok_lines

    def test_another_file_alongside_the_fold_is_not_a_fold(self):
        failures, _ = self.gate(
            self.changelog(self.AFTER),
            self.changelog(self.BEFORE),
            changed=[*self.CHANGED, "docs/source/index.rst"],
        )
        assert len(failures) == 1
        assert "only the release PR's apply removes fragments" in failures[0]

    def test_a_rewritten_release_heading_is_not_a_fold(self):
        """A heading that moved is a release being cut or re-cut, not a top-up."""
        head = self.changelog(self.AFTER).replace(
            "## [2026.9.0b3] - 2026-09-15", "## [2026.9.0b3] - 2026-09-16"
        )
        failures, _ = self.gate(head, self.changelog(self.BEFORE))
        assert len(failures) == 1
        assert "only the release PR's apply removes fragments" in failures[0]

    def test_a_file_that_is_not_a_fragment_among_the_deletions_is_not_a_fold(self):
        deleted = [*self.DELETED, "changelog.d/notes.txt"]
        failures, _ = self.gate(
            self.changelog(self.AFTER),
            self.changelog(self.BEFORE),
            changed=["CHANGELOG.md", *deleted],
            deleted=deleted,
        )
        assert len(failures) == 1
        assert "only the release PR's apply removes fragments" in failures[0]

    def test_without_a_tag_probe_the_shape_is_never_recognized(self):
        """A caller that cannot ask the remote gets the plain refusal."""
        failures, _ = cf.gate_failures(
            self.CHANGED, [], self.DELETED, self.changelog(self.AFTER), self.changelog(self.BEFORE)
        )
        assert len(failures) == 1
        assert "only the release PR's apply removes fragments" in failures[0]

    def test_a_release_with_many_fragments_folded_and_rewritten_passes(self):
        """The shape as a real release meets it: rewritten, merged, some nested.

        Fourteen fragments, five of them `internal`, folded into nine bullets
        whose wording is the release notes' own. Nothing a fragment said
        survives verbatim, which is why the fold is recognized by what the
        section gained rather than by matching its text.
        """
        names = [
            "ariel-panel-registry.fixed.md",
            "ariel-search-mode-registry.fixed.md",
            "asksage-api-key-variable.fixed.md",
            "compose-template-hygiene.internal.md",
            "connector-shim-reexports.internal.md",
            "drift-render-render-names.fixed.md",
            "health-status-order.internal.md",
            "lazy-export-maps.internal.md",
            "queue-unfamiliar-state.fixed.md",
            "service-site-ca.fixed.md",
            "shared-config-guards.internal.md",
            "tango-host-example.changed.md",
            "watcher-deletion-subtree.fixed.md",
            "watcher-listing-primitive.internal.md",
        ]
        deleted = [f"changelog.d/{name}" for name in names]
        head = self.changelog(
            f"{self.BEFORE}"
            "- ARIEL reaches the adapters and modules a deployment registered itself,\n"
            "  whichever way it is entered.\n"
            "- A build names the credential it is missing instead of failing inside the\n"
            "  build, and the environment file lists the variable.\n"
            "  - The provider table spells the variable out.\n"
            "- Operator-facing copy no longer assumes one facility's vocabulary.\n"
        )
        failures, ok_lines = self.gate(
            head,
            self.changelog(self.BEFORE),
            changed=["CHANGELOG.md", *deleted],
            deleted=deleted,
        )
        assert failures == []
        assert "✓ pre-tag top-up: 14 fragment(s) folded into ## [2026.9.0b3] (untagged)" in ok_lines


# ---------------------------------------------------------------------------
# The CLI. Git is answered from a table, so nothing below builds a repository.
# ---------------------------------------------------------------------------

BASE_SHA = "a" * 40
MERGE_BASE = "b" * 40

CHANGELOG = (
    "# Changelog\n"
    "\n"
    "## [Unreleased]\n"
    "\n"
    "### Fixed\n"
    "\n"
    "- an entry that was already here\n"
    "\n"
    "## [2026.8.0] - 2026-08-20\n"
    "\n"
    "### Fixed\n"
    "\n"
    "- something in the last release\n"
)


def completed(
    stdout: str = "", returncode: int = 0, stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    """One finished git call."""
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


class FakeGit:
    """git as a lookup table, recording what it was asked.

    Anything the table does not answer comes back the way git does for a
    revision it cannot resolve, so a test that forgets an entry fails on the
    exit code rather than on a KeyError.
    """

    def __init__(self, table: dict[tuple[str, ...], subprocess.CompletedProcess[str]]):
        self.table = table
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        return self.table.get(tuple(argv), completed(returncode=128, stderr="fatal: bad revision"))


def git_table(
    *,
    diff: str = "",
    base_text: str = CHANGELOG,
    ref: str = "origin/main",
    log: str = "",
    untracked: str | None = None,
) -> dict[tuple[str, ...], subprocess.CompletedProcess[str]]:
    """A table for one green ``check``: base resolves, merge base, diff, log, show.

    With *untracked* the table answers ``check --worktree``: the diff runs
    against the working tree and the untracked listing returns *untracked*.
    """
    diff_key: tuple[str, ...] = ("git", "diff", "--name-status", "-z", "--no-renames", MERGE_BASE)
    table = {
        ("git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"): completed(
            f"{BASE_SHA}\n"
        ),
        ("git", "merge-base", BASE_SHA, "HEAD"): completed(f"{MERGE_BASE}\n"),
        ("git", "log", "--format=%B", f"{MERGE_BASE}..HEAD"): completed(log),
        ("git", "show", f"{MERGE_BASE}:CHANGELOG.md"): completed(base_text),
    }
    if untracked is None:
        table[(*diff_key, "HEAD")] = completed(diff)
    else:
        table[diff_key] = completed(diff)
        table[("git", "ls-files", "-z", "--others", "--exclude-standard")] = completed(untracked)
    return table


def diff_z(*pairs: tuple[str, str]) -> str:
    """``git diff --name-status -z`` output for *pairs* of ``(status, path)``."""
    return "".join(f"{status}\0{path}\0" for status, path in pairs)


class TestResolveBase:
    """Which spelling of the base ref is tried, and in which order.

    In a fresh CI checkout the only copy of `main` is `origin/main`, and on a
    developer's machine `HEAD~1` must not be looked for under `origin/`. One
    rule covers both, and its edges are what these tests pin.
    """

    @staticmethod
    def rev_parse(ref: str) -> tuple[str, ...]:
        return ("git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")

    @pytest.mark.parametrize(
        ("name", "tried"),
        [
            pytest.param("main", "origin/main", id="plain-name-under-origin-first"),
            pytest.param("origin/main", "origin/main", id="already-qualified-ref-as-given"),
            # `HEAD~1` is not a branch name; `origin/HEAD~1` must not come first.
            pytest.param("HEAD~1", "HEAD~1", id="revision-expression-as-given"),
            pytest.param("HEAD", "HEAD", id="head-is-not-a-branch-name"),
        ],
    )
    def test_a_ref_is_resolved_by_the_first_spelling_tried_for_it(self, name, tried):
        git = FakeGit({self.rev_parse(tried): completed(f"{BASE_SHA}\n")})
        assert cf.resolve_base(name, git) == BASE_SHA
        assert git.calls == [list(self.rev_parse(tried))]

    def test_a_plain_name_falls_back_to_the_local_branch(self):
        git = FakeGit({self.rev_parse("main"): completed(f"{BASE_SHA}\n")})
        assert cf.resolve_base("main", git) == BASE_SHA
        assert [call[-1] for call in git.calls] == ["origin/main^{commit}", "main^{commit}"]

    def test_an_unresolvable_ref_is_none_after_both_spellings(self):
        git = FakeGit({})
        assert cf.resolve_base("nope", git) is None
        assert [call[-1] for call in git.calls] == ["origin/nope^{commit}", "nope^{commit}"]

    def test_a_success_with_no_output_is_not_a_resolution(self):
        """`--quiet` says nothing when it finds nothing; an empty sha is not one."""
        git = FakeGit({self.rev_parse("origin/main"): completed("\n")})
        assert cf.resolve_base("main", git) is None


class TestParseNameStatus:
    def test_pairs_are_read_two_fields_at_a_time(self):
        assert cf.parse_name_status(diff_z(("M", "a.py"), ("A", "b.py"))) == [
            ("M", "a.py"),
            ("A", "b.py"),
        ]

    def test_a_path_with_a_space_survives(self):
        """The whole reason the diff is asked for with `-z`."""
        assert cf.parse_name_status(diff_z(("M", "src/osprey/a b.py"))) == [
            ("M", "src/osprey/a b.py")
        ]

    def test_an_empty_diff_is_no_pairs(self):
        assert cf.parse_name_status("") == []


class TestMain:
    """The two subcommands end to end, with git faked and files in tmp_path."""

    @staticmethod
    def fixture(tmp_path: Path, head_text: str = CHANGELOG) -> tuple[Path, Path]:
        """A fragment directory and a changelog file to point the CLI at."""
        directory = tmp_path / "changelog.d"
        directory.mkdir()
        (directory / "README.md").write_text("how to write one\n", encoding="utf-8")
        changelog = tmp_path / "CHANGELOG.md"
        changelog.write_text(head_text, encoding="utf-8")
        return directory, changelog

    @staticmethod
    def check_argv(directory: Path, changelog: Path, *extra: str) -> list[str]:
        return ["check", "--dir", str(directory), "--changelog", str(changelog), *extra]

    # ---- check: the environment exit code --------------------------------

    def test_an_unresolvable_base_is_an_environment_error(self, tmp_path, capsys):
        directory, changelog = self.fixture(tmp_path)
        code = cf.main(self.check_argv(directory, changelog), FakeGit({}))
        assert code == 2
        err = capsys.readouterr().err
        assert "base ref origin/main not found" in err
        assert "git fetch origin <branch>" in err
        assert "fetch-depth: 0" in err

    def test_an_empty_merge_base_is_an_environment_error(self, tmp_path, capsys):
        """A shallow clone answers `merge-base` with success and nothing else."""
        directory, changelog = self.fixture(tmp_path)
        table = git_table()
        table[("git", "merge-base", BASE_SHA, "HEAD")] = completed("\n")
        code = cf.main(self.check_argv(directory, changelog), FakeGit(table))
        assert code == 2
        assert (
            "no common ancestor — shallow clone? git fetch --unshallow" in capsys.readouterr().err
        )

    def test_a_failing_merge_base_is_an_environment_error(self, tmp_path, capsys):
        directory, changelog = self.fixture(tmp_path)
        table = git_table()
        table[("git", "merge-base", BASE_SHA, "HEAD")] = completed(
            returncode=1, stderr="fatal: refusing"
        )
        code = cf.main(self.check_argv(directory, changelog), FakeGit(table))
        assert code == 2
        assert "no common ancestor" in capsys.readouterr().err

    def test_a_failing_diff_names_the_command(self, tmp_path, capsys):
        directory, changelog = self.fixture(tmp_path)
        table = git_table()
        table[("git", "diff", "--name-status", "-z", "--no-renames", MERGE_BASE, "HEAD")] = (
            completed(returncode=128, stderr="fatal: bad object")
        )
        code = cf.main(self.check_argv(directory, changelog), FakeGit(table))
        assert code == 2
        err = capsys.readouterr().err
        assert "git diff --name-status -z --no-renames" in err
        assert "fatal: bad object" in err

    def test_a_failing_log_names_the_command(self, tmp_path, capsys):
        directory, changelog = self.fixture(tmp_path)
        table = git_table()
        table[("git", "log", "--format=%B", f"{MERGE_BASE}..HEAD")] = completed(
            returncode=128, stderr="fatal: bad revision"
        )
        code = cf.main(self.check_argv(directory, changelog), FakeGit(table))
        assert code == 2
        err = capsys.readouterr().err
        assert f"git log --format=%B {MERGE_BASE}..HEAD failed" in err
        assert "fatal: bad revision" in err

    def test_a_trailer_in_the_range_retires_a_deleted_fragment(self, tmp_path, capsys):
        directory, changelog = self.fixture(tmp_path)
        git = FakeGit(
            git_table(
                diff=diff_z(("M", "docs/source/index.rst"), ("D", "changelog.d/old.fixed.md")),
                log="refactor(x)!: remove a component\n\nRetires-fragment: old.fixed.md\n",
            )
        )
        code = cf.main(self.check_argv(directory, changelog), git)
        assert code == 0
        assert capsys.readouterr().out.splitlines()[-1] == (
            "✓ 1 fragment(s) retired by a Retires-fragment trailer: changelog.d/old.fixed.md"
        )

    def test_a_failing_show_names_the_command(self, tmp_path, capsys):
        directory, changelog = self.fixture(tmp_path)
        table = git_table()
        table[("git", "show", f"{MERGE_BASE}:CHANGELOG.md")] = completed(
            returncode=128, stderr="fatal: path does not exist"
        )
        code = cf.main(self.check_argv(directory, changelog), FakeGit(table))
        assert code == 2
        err = capsys.readouterr().err
        assert f"git show {MERGE_BASE}:CHANGELOG.md" in err
        assert "fatal: path does not exist" in err

    # ---- check: the report -----------------------------------------------

    def test_a_green_run_prints_three_lines_and_exits_zero(self, tmp_path, capsys):
        directory, changelog = self.fixture(tmp_path)
        write(directory, "745.fixed.md", "the gate no longer eats the last line.\n")
        git = FakeGit(
            git_table(
                diff=diff_z(("M", "src/osprey/cli/build.py"), ("A", "changelog.d/745.fixed.md"))
            )
        )
        code = cf.main(self.check_argv(directory, changelog), git)
        assert code == 0
        assert capsys.readouterr().out.splitlines() == [
            "✓ changelog.d: 1 fragment(s) valid",
            "✓ changelog gate: changelog.d/745.fixed.md added for 1 changed file(s) "
            "under src/, packages/, plugins/",
            "✓ [Unreleased]: untouched",
        ]

    def test_a_documentation_only_pull_request_needs_no_fragment(self, tmp_path, capsys):
        directory, changelog = self.fixture(tmp_path)
        git = FakeGit(git_table(diff=diff_z(("M", "docs/source/index.rst"))))
        code = cf.main(self.check_argv(directory, changelog), git)
        assert code == 0
        assert capsys.readouterr().out.splitlines() == [
            "✓ changelog.d: 0 fragment(s) valid",
            "✓ changelog gate: no src/ or packages/ or plugins/ changes — no fragment required",
            "✓ [Unreleased]: untouched",
        ]

    def test_a_red_run_reports_every_offender_at_once(self, tmp_path, capsys):
        """Four problems, one run: a contributor should not fix them one per push."""
        head_text = CHANGELOG.replace(
            "- an entry that was already here\n",
            "- an entry that was already here\n- one written by hand\n",
        )
        directory, changelog = self.fixture(tmp_path, head_text)
        write(directory, "745.tweaked.md", "an unknown type.\n")
        git = FakeGit(
            git_table(
                diff=diff_z(("M", "src/osprey/a b.py"), ("D", "changelog.d/old.fixed.md")),
            )
        )
        code = cf.main(self.check_argv(directory, changelog), git)
        assert code == 1
        out = capsys.readouterr().out
        assert '✗ 745.tweaked.md: unknown type "tweaked"' in out
        assert "✗ no changelog fragment for 1 changed file(s)" in out
        assert "✗ this PR adds to ## [Unreleased] by hand" in out
        assert "✗ 1 fragment(s) deleted" in out
        # The gated path came through `-z`, and detail lines are indented by two.
        assert "  src/osprey/a b.py" in out.splitlines()
        assert "  changelog.d/old.fixed.md" in out.splitlines()

    def test_a_malformed_fragment_fails_a_run_whose_gate_is_green(self, tmp_path, capsys):
        directory, changelog = self.fixture(tmp_path)
        write(directory, "745.fixed.md", "- already a bullet\n")
        git = FakeGit(git_table(diff=diff_z(("M", "docs/source/index.rst"))))
        code = cf.main(self.check_argv(directory, changelog), git)
        assert code == 1
        out = capsys.readouterr().out
        assert "✗ 745.fixed.md: a fragment must open with prose" in out
        assert "fragment(s) valid" not in out
        assert "✓ [Unreleased]: untouched" in out

    def test_the_base_ref_can_be_a_revision_expression(self, tmp_path):
        directory, changelog = self.fixture(tmp_path)
        git = FakeGit(git_table(ref="HEAD~1"))
        code = cf.main(self.check_argv(directory, changelog, "--base", "HEAD~1"), git)
        assert code == 0
        assert git.calls[0][-1] == "HEAD~1^{commit}"

    def test_a_missing_fragment_directory_is_not_an_error(self, tmp_path, capsys):
        """A branch cut before this landed still has to be able to pass."""
        _, changelog = self.fixture(tmp_path)
        git = FakeGit(git_table(diff=diff_z(("M", "README.md"))))
        code = cf.main(self.check_argv(tmp_path / "absent", changelog), git)
        assert code == 0
        assert "✓ changelog.d: 0 fragment(s) valid" in capsys.readouterr().out

    # ---- check: the pre-tag top-up ---------------------------------------

    LS_REMOTE = ("git", "ls-remote", "--tags", "origin", "refs/tags/v2026.9.0b3")

    @staticmethod
    def topup_table(tag: subprocess.CompletedProcess[str] | None = None) -> dict:
        """A table for one top-up-shaped `check`, with the tag answer of *tag*."""
        deleted = [("D", path) for path in TestPreTagTopup.DELETED]
        table = git_table(
            diff=diff_z(("M", "CHANGELOG.md"), *deleted),
            base_text=TestPreTagTopup.changelog(TestPreTagTopup.BEFORE),
        )
        if tag is not None:
            table[TestMain.LS_REMOTE] = tag
        return table

    def test_a_pre_tag_top_up_passes_the_cli(self, tmp_path, capsys):
        directory, changelog = self.fixture(
            tmp_path, TestPreTagTopup.changelog(TestPreTagTopup.AFTER)
        )
        git = FakeGit(self.topup_table(completed("")))
        code = cf.main(self.check_argv(directory, changelog), git)
        assert code == 0
        assert TestPreTagTopup.OK_LINE in capsys.readouterr().out
        assert list(self.LS_REMOTE) in git.calls

    def test_a_tagged_version_refuses_the_top_up_at_the_cli(self, tmp_path, capsys):
        directory, changelog = self.fixture(
            tmp_path, TestPreTagTopup.changelog(TestPreTagTopup.AFTER)
        )
        git = FakeGit(self.topup_table(completed(f"{BASE_SHA}\trefs/tags/v2026.9.0b3\n")))
        code = cf.main(self.check_argv(directory, changelog), git)
        assert code == 1
        assert "✗ 3 fragment(s) deleted" in capsys.readouterr().out

    def test_an_unreachable_remote_refuses_the_top_up_and_names_the_call(self, tmp_path, capsys):
        """Exit 1, not 2: the fragments are still deleted, the shape is just unproven."""
        directory, changelog = self.fixture(
            tmp_path, TestPreTagTopup.changelog(TestPreTagTopup.AFTER)
        )
        git = FakeGit(self.topup_table())
        code = cf.main(self.check_argv(directory, changelog), git)
        assert code == 1
        out = capsys.readouterr().out
        assert "git ls-remote --tags origin refs/tags/v2026.9.0b3 failed" in out
        assert "fatal: bad revision" in out

    def test_an_ordinary_pull_request_never_asks_the_remote(self, tmp_path):
        """The tag question is asked only where a deletion has to be explained."""
        directory, changelog = self.fixture(tmp_path)
        write(directory, "745.fixed.md", "the gate no longer eats the last line.\n")
        git = FakeGit(
            git_table(
                diff=diff_z(("M", "src/osprey/cli/build.py"), ("A", "changelog.d/745.fixed.md"))
            )
        )
        assert cf.main(self.check_argv(directory, changelog), git) == 0
        assert not any("ls-remote" in call for call in git.calls)

    # ---- apply ------------------------------------------------------------

    def test_apply_folds_deletes_and_says_what_to_stage(self, tmp_path, capsys):
        directory, changelog = self.fixture(tmp_path)
        write(directory, "745.fixed.md", "the gate no longer eats the last line.\n")
        write(directory, "banner.added.md", "a banner naming the control target.\n")
        write(directory, "cleanup.internal.md", "moved a helper.\n")

        assert cf.main(["apply", "--changelog", str(changelog), "--dir", str(directory)]) == 0

        text = changelog.read_text(encoding="utf-8")
        assert "- the gate no longer eats the last line. (#745)" in text
        assert "### Added\n\n- a banner naming the control target." in text
        assert "moved a helper" not in text
        assert sorted(path.name for path in directory.iterdir()) == ["README.md"]
        assert capsys.readouterr().out.splitlines() == [
            "changelog.d/banner.added.md -> ### Added",
            "changelog.d/745.fixed.md -> ### Fixed (#745)",
            "changelog.d/cleanup.internal.md -> internal, not rendered",
            "stage with: git add -A changelog.d/ CHANGELOG.md",
        ]

    def test_a_second_apply_has_nothing_to_do(self, tmp_path, capsys):
        directory, changelog = self.fixture(tmp_path)
        write(directory, "745.fixed.md", "the gate no longer eats the last line.\n")
        argv = ["apply", "--changelog", str(changelog), "--dir", str(directory)]
        assert cf.main(argv) == 0
        before = changelog.read_text(encoding="utf-8")
        capsys.readouterr()

        assert cf.main(argv) == 0
        assert capsys.readouterr().out == "changelog.d: no fragments; nothing to do\n"
        assert changelog.read_text(encoding="utf-8") == before

    def test_apply_refuses_a_directory_that_does_not_validate(self, tmp_path, capsys):
        directory, changelog = self.fixture(tmp_path)
        bad = write(directory, "745.tweaked.md", "an unknown type.\n")
        code = cf.main(["apply", "--changelog", str(changelog), "--dir", str(directory)])
        assert code == 1
        assert '✗ 745.tweaked.md: unknown type "tweaked"' in capsys.readouterr().out
        assert bad.exists()
        assert changelog.read_text(encoding="utf-8") == CHANGELOG

    def test_apply_refuses_a_changelog_with_no_unreleased_heading(self, tmp_path, capsys):
        """After the rotation there is nowhere to fold into — say so, keep the files."""
        rotated = CHANGELOG.replace("## [Unreleased]\n", "## [2026.9.0] - 2026-09-01\n")
        directory, changelog = self.fixture(tmp_path, rotated)
        fragment = write(directory, "745.fixed.md", "the gate no longer eats the last line.\n")
        code = cf.main(["apply", "--changelog", str(changelog), "--dir", str(directory)])
        assert code == 1
        assert "✗ no ## [Unreleased] heading" in capsys.readouterr().out
        assert fragment.exists()
        assert changelog.read_text(encoding="utf-8") == rotated

    # ---- the runner, and failures that belong to the environment ----------

    def test_the_default_runner_pins_utf8_and_the_repository_root(self, monkeypatch):
        """git output carries em dashes and ✓; the ambient locale must not decide."""
        captured: dict[str, object] = {}

        def fake_run(argv, **kwargs):
            captured.update(kwargs)
            return subprocess.CompletedProcess(argv, 0, "", "")

        scoped(monkeypatch, cf, "subprocess", run=fake_run)
        cf._run(["git", "status"])
        assert captured["encoding"] == "utf-8"
        assert captured["text"] is True
        assert captured["capture_output"] is True
        assert captured["cwd"] == cf.REPO_ROOT

    def test_an_environment_error_does_not_hide_the_fragment_errors(self, tmp_path, capsys):
        """Exit 2 answers a different question; say the exit-1 problems are still there."""
        directory, changelog = self.fixture(tmp_path)
        write(directory, "745.tweaked.md", "an unknown type.\n")
        code = cf.main(self.check_argv(directory, changelog), FakeGit({}))
        assert code == 2
        captured = capsys.readouterr()
        assert '✗ 745.tweaked.md: unknown type "tweaked"' in captured.out
        assert "1 fragment error(s) reported above are separate" in captured.err

    def test_check_reports_a_changelog_it_cannot_decode(self, tmp_path, capsys):
        """A changelog that is not UTF-8 is the environment's problem, not a
        traceback — the same exit the unreadable-file case gets."""
        directory, changelog = self.fixture(tmp_path)
        changelog.write_bytes(b"# Changelog\n\n## [Unreleased]\n\ncaf\xe9\n")
        code = cf.main(self.check_argv(directory, changelog), FakeGit(git_table()))
        assert code == 2
        assert f"cannot read {changelog}" in capsys.readouterr().err

    def test_apply_reports_a_changelog_it_cannot_decode(self, tmp_path, capsys):
        directory, changelog = self.fixture(tmp_path)
        fragment = write(directory, "745.fixed.md", "A bug.\n")
        changelog.write_bytes(b"# Changelog\n\n## [Unreleased]\n\ncaf\xe9\n")
        code = cf.main(["apply", "--changelog", str(changelog), "--dir", str(directory)])
        assert code == 2
        assert f"cannot read {changelog}" in capsys.readouterr().err
        assert fragment.exists()

    def test_a_changelog_that_cannot_be_written_is_an_environment_error(
        self, tmp_path, capsys, monkeypatch
    ):
        directory, changelog = self.fixture(tmp_path)
        fragment = write(directory, "745.fixed.md", "A bug.\n")
        monkeypatch.setattr(Path, "write_text", refuse_io)
        code = cf.main(["apply", "--changelog", str(changelog), "--dir", str(directory)])
        assert code == 2
        assert f"cannot write {changelog}" in capsys.readouterr().err
        assert fragment.exists()

    def test_a_fragment_that_cannot_be_deleted_is_named(self, tmp_path, capsys, monkeypatch):
        """The changelog is already written, so a survivor would be folded in twice."""
        directory, changelog = self.fixture(tmp_path)
        fragment = write(directory, "745.fixed.md", "A bug.\n")
        monkeypatch.setattr(Path, "unlink", refuse_io)
        code = cf.main(["apply", "--changelog", str(changelog), "--dir", str(directory)])
        assert code == 2
        err = capsys.readouterr().err
        assert "1 fragment(s) could not be deleted" in err
        assert str(fragment) in err
        assert "- A bug. (#745)" in changelog.read_text(encoding="utf-8")


class TestWorktree:
    """``check --worktree`` judges the merge base against the working tree.

    A real repository, because what is staged, unstaged or untracked is git's
    answer and a lookup table would only restate the implementation.
    """

    @staticmethod
    def git(repo: Path, *args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )

    @pytest.fixture
    def repo(self, tmp_path: Path) -> Path:
        """A ``base`` commit holding the changelog and the fragment directory, on ``work``."""
        repo = tmp_path / "repo"
        (repo / "src").mkdir(parents=True)
        (repo / "src" / "x.py").write_text("x = 1\n", encoding="utf-8")
        (repo / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
        write(repo / "changelog.d", "README.md", "how to write one\n")
        self.git(repo, "init", "--initial-branch", "base")
        self.git(repo, "add", "-A")
        self.git(repo, "commit", "--no-gpg-sign", "-m", "base")
        self.git(repo, "checkout", "-b", "work")
        return repo

    def check(self, repo: Path, *extra: str) -> int:
        def run(argv: list[str]) -> subprocess.CompletedProcess[str]:
            return subprocess.run(argv, cwd=repo, capture_output=True, text=True, timeout=60)

        argv = ["check", "--base", "base", *extra]
        argv += ["--dir", str(repo / "changelog.d"), "--changelog", str(repo / "CHANGELOG.md")]
        return cf.main(argv, run)

    def stage_source_edit(self, repo: Path) -> None:
        (repo / "src" / "x.py").write_text("x = 2\n", encoding="utf-8")
        self.git(repo, "add", "src/x.py")

    def test_a_staged_gated_edit_without_a_fragment_fails(self, repo):
        self.stage_source_edit(repo)
        assert self.check(repo, "--worktree") == 1

    def test_a_staged_fragment_counts(self, repo):
        self.stage_source_edit(repo)
        write(repo / "changelog.d", "x.fixed.md", "x is two.\n")
        self.git(repo, "add", "changelog.d/x.fixed.md")
        assert self.check(repo, "--worktree") == 0

    def test_an_untracked_fragment_counts(self, repo):
        self.stage_source_edit(repo)
        write(repo / "changelog.d", "x.fixed.md", "x is two.\n")
        assert self.check(repo, "--worktree") == 0

    def test_without_it_a_staged_fragment_does_not_count(self, repo):
        self.stage_source_edit(repo)
        self.git(repo, "commit", "--no-gpg-sign", "-m", "x is two")
        write(repo / "changelog.d", "x.fixed.md", "x is two.\n")
        self.git(repo, "add", "changelog.d/x.fixed.md")
        assert self.check(repo) == 1
        assert self.check(repo, "--worktree") == 0

    def test_the_diff_reaches_the_working_tree_and_the_untracked_files(self, tmp_path):
        directory, changelog = TestMain.fixture(tmp_path)
        write(directory, "745.fixed.md", "the gate no longer eats the last line.\n")
        git = FakeGit(
            git_table(
                diff=diff_z(("M", "src/osprey/cli/build.py")),
                untracked="changelog.d/745.fixed.md\0",
            )
        )
        argv = TestMain.check_argv(directory, changelog, "--worktree")
        assert cf.main(argv, git) == 0
        assert ["git", "diff", "--name-status", "-z", "--no-renames", MERGE_BASE] in git.calls
        assert ["git", "ls-files", "-z", "--others", "--exclude-standard"] in git.calls


CONNECTORS = "packages/osprey-connectors"
FACILITY = "packages/osprey-facility"
PANELS = "packages/osprey-panels"
#: Each package tree with the path, relative to its root, of a file it ships.
PACKAGE_TREES = [
    pytest.param(cf.CONNECTORS_TREE, "src/osprey_connectors/b.py", id="connectors"),
    pytest.param(cf.FACILITY_TREE, "src/osprey_facility/c.py", id="facility"),
]


class TestTrees:
    """One changelog per tag stream: each tree's rules over its own paths."""

    def test_the_framework_tree_does_not_reach_into_a_package(self):
        paths = [
            "src/osprey/a.py",
            f"{CONNECTORS}/src/osprey_connectors/b.py",
            f"{FACILITY}/src/osprey_facility/c.py",
            "packages/x/d.py",
        ]
        assert cf.tree_paths(cf.FRAMEWORK_TREE, paths) == ["src/osprey/a.py", "packages/x/d.py"]

    def test_the_unpublished_panels_package_is_gated_by_the_framework_tree(self):
        """osprey-panels releases on no tag stream, so it has no tree: a change
        to it needs a root fragment, as any other workspace member's does."""
        own = f"{PANELS}/src/osprey_panels/d.py"
        assert cf.tree_paths(cf.FRAMEWORK_TREE, [own]) == [own]
        assert cf.needs_fragment([own], cf.FRAMEWORK_TREE.gated)
        for tree in cf.TREES[1:]:
            assert cf.tree_paths(tree, [own]) == []
        assert not (cf.REPO_ROOT / PANELS / cf.FRAGMENT_DIR).exists()
        assert not (cf.REPO_ROOT / PANELS / cf.CHANGELOG).exists()

    @pytest.mark.parametrize(("tree", "own"), PACKAGE_TREES)
    def test_a_package_tree_sees_its_paths_and_not_its_siblings(self, tree, own):
        paths = [
            "src/osprey/a.py",
            f"{CONNECTORS}/src/osprey_connectors/b.py",
            f"{FACILITY}/src/osprey_facility/c.py",
            f"{PANELS}/src/osprey_panels/d.py",
        ]
        assert cf.tree_paths(tree, paths) == [own]

    @pytest.mark.parametrize(("tree", "own"), PACKAGE_TREES)
    def test_a_package_tree_gates_what_ships_and_not_its_tests(self, tree, own):
        package = own.split("/")[1]
        gated = tree.gated
        assert cf.needs_fragment([own], gated)
        assert cf.needs_fragment(["pyproject.toml"], gated)
        assert cf.needs_fragment(["README.md"], gated)
        assert not cf.needs_fragment([f"tests/{package}_tests/test_x.py"], gated)
        assert not cf.needs_fragment(["CHANGELOG.md", "changelog.d/x.fixed.md"], gated)

    def test_the_trees_are_the_three_release_streams(self):
        assert [(t.root, t.tag_prefix) for t in cf.TREES] == [
            ("", "v"),
            (CONNECTORS, "osprey-connectors-v"),
            (FACILITY, "osprey-facility-v"),
        ]

    @pytest.mark.parametrize("package", [CONNECTORS, FACILITY, PANELS])
    def test_a_package_sdist_ships_no_fragments_and_no_repo_checks(self, package):
        import tomllib

        pyproject = cf.REPO_ROOT / package / "pyproject.toml"
        hatch = tomllib.loads(pyproject.read_text(encoding="utf-8"))["tool"]["hatch"]
        exclude = hatch["build"]["targets"]["sdist"]["exclude"]
        # Only a package with a tree has fragments to keep out.
        has_tree = package in [tree.root for tree in cf.TREES]
        assert (cf.FRAGMENT_DIR in exclude) is has_tree
        assert "repo_checks.py" in exclude

    @pytest.mark.parametrize(
        ("tree", "tag"),
        [
            pytest.param(cf.CONNECTORS_TREE, "osprey-connectors-v2026.10.0", id="connectors"),
            pytest.param(cf.FACILITY_TREE, "osprey-facility-v2026.10.0", id="facility"),
        ],
    )
    def test_a_package_tag_probe_asks_for_the_package_tag(self, tree, tag):
        git = FakeGit({})
        with pytest.raises(cf.ProbeError, match=f"refs/tags/{tag}"):
            cf.tag_probe(git, tree.tag_prefix)("2026.10.0")

    @pytest.mark.parametrize("package", [CONNECTORS, FACILITY])
    def test_the_package_ships_its_tree(self, package):
        """The live package carries the changelog pair its tree names."""
        root = cf.REPO_ROOT / package
        assert (root / cf.FRAGMENT_DIR / cf.KEEP).is_file()
        assert "## [Unreleased]" in (root / cf.CHANGELOG).read_text(encoding="utf-8")
        _, errors = cf.validate_dir(root / cf.FRAGMENT_DIR)
        assert errors == []

    # ---- check over both trees, from a repository laid out in tmp_path -----

    @staticmethod
    def repo(tmp_path: Path, monkeypatch) -> Path:
        for root in ("", CONNECTORS, FACILITY):
            base = tmp_path / root
            write(base / "changelog.d", "README.md", "how to write one\n")
            (base / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
        monkeypatch.setattr(cf, "REPO_ROOT", tmp_path)
        return tmp_path

    @staticmethod
    def table(diff: str, untracked: str | None = None) -> dict:
        """:func:`git_table`, with each package tree's base changelog shown as well."""
        table = git_table(diff=diff, untracked=untracked)
        for package in (CONNECTORS, FACILITY):
            table[("git", "show", f"{MERGE_BASE}:{package}/CHANGELOG.md")] = completed(CHANGELOG)
        return table

    def test_a_facility_change_needs_a_facility_fragment(self, tmp_path, monkeypatch, capsys):
        root = self.repo(tmp_path, monkeypatch)
        write(root / CONNECTORS / "changelog.d", "745.fixed.md", "a connectors fix.\n")
        diff = diff_z(
            ("M", f"{FACILITY}/src/osprey_facility/b.py"),
            ("A", f"{CONNECTORS}/changelog.d/745.fixed.md"),
        )
        assert cf.main(["check"], FakeGit(self.table(diff))) == 1
        out = capsys.readouterr().out
        assert f"{FACILITY}/ (its own CHANGELOG.md, osprey-facility-v* tags):" in out
        assert "✗ no changelog fragment for 1 changed file(s) under src/, pyproject.toml" in out
        assert f"  add {FACILITY}/changelog.d/<name>.<type>.md" in out

    def test_a_facility_fragment_satisfies_a_facility_change(self, tmp_path, monkeypatch, capsys):
        root = self.repo(tmp_path, monkeypatch)
        write(root / FACILITY / "changelog.d", "745.fixed.md", "a facility fix.\n")
        diff = diff_z(
            ("M", f"{FACILITY}/src/osprey_facility/b.py"),
            ("A", f"{FACILITY}/changelog.d/745.fixed.md"),
        )
        assert cf.main(["check"], FakeGit(self.table(diff))) == 0
        out = capsys.readouterr().out
        assert f"✓ {FACILITY}/changelog.d: 1 fragment(s) valid" in out
        assert f"{FACILITY}/ (its own CHANGELOG.md, osprey-facility-v* tags):" in out

    def test_apply_with_the_facility_root_folds_that_tree_alone(self, tmp_path, monkeypatch):
        root = self.repo(tmp_path, monkeypatch)
        write(root / FACILITY / "changelog.d", "745.fixed.md", "a facility fix.\n")
        assert cf.main(["apply", "--root", FACILITY]) == 0
        text = (root / FACILITY / "CHANGELOG.md").read_text(encoding="utf-8")
        assert "- a facility fix. (#745)" in text
        assert "a facility fix" not in (root / CONNECTORS / "CHANGELOG.md").read_text(
            encoding="utf-8"
        )
        assert "a facility fix" not in (root / "CHANGELOG.md").read_text(encoding="utf-8")

    def test_a_connectors_change_needs_a_connectors_fragment(self, tmp_path, monkeypatch, capsys):
        root = self.repo(tmp_path, monkeypatch)
        write(root / "changelog.d", "745.fixed.md", "a framework fix.\n")
        diff = diff_z(
            ("M", f"{CONNECTORS}/src/osprey_connectors/b.py"), ("A", "changelog.d/745.fixed.md")
        )
        assert cf.main(["check"], FakeGit(self.table(diff))) == 1
        out = capsys.readouterr().out
        assert f"{CONNECTORS}/ (its own CHANGELOG.md, osprey-connectors-v* tags):" in out
        assert "✗ no changelog fragment for 1 changed file(s) under src/, pyproject.toml" in out
        assert f"  add {CONNECTORS}/changelog.d/<name>.<type>.md" in out

    def test_a_connectors_fragment_satisfies_a_connectors_change(
        self, tmp_path, monkeypatch, capsys
    ):
        root = self.repo(tmp_path, monkeypatch)
        write(root / CONNECTORS / "changelog.d", "745.fixed.md", "a connectors fix.\n")
        diff = diff_z(
            ("M", f"{CONNECTORS}/src/osprey_connectors/b.py"),
            ("A", f"{CONNECTORS}/changelog.d/745.fixed.md"),
        )
        assert cf.main(["check"], FakeGit(self.table(diff))) == 0
        assert capsys.readouterr().out.splitlines() == [
            "✓ changelog.d: 0 fragment(s) valid",
            f"✓ {CONNECTORS}/changelog.d: 1 fragment(s) valid",
            # The untouched facility tree is validated, never diffed.
            f"✓ {FACILITY}/changelog.d: 0 fragment(s) valid",
            "✓ changelog gate: no src/ or packages/ or plugins/ changes — no fragment required",
            "✓ [Unreleased]: untouched",
            f"{CONNECTORS}/ (its own CHANGELOG.md, osprey-connectors-v* tags):",
            "✓ changelog gate: changelog.d/745.fixed.md added for 1 changed file(s) "
            "under src/, pyproject.toml, README.md",
            "✓ [Unreleased]: untouched",
        ]

    def test_a_connectors_fragment_does_not_cover_a_framework_change(
        self, tmp_path, monkeypatch, capsys
    ):
        root = self.repo(tmp_path, monkeypatch)
        write(root / CONNECTORS / "changelog.d", "745.fixed.md", "a connectors fix.\n")
        diff = diff_z(("M", "src/osprey/a.py"), ("A", f"{CONNECTORS}/changelog.d/745.fixed.md"))
        assert cf.main(["check"], FakeGit(self.table(diff))) == 1
        assert "✗ no changelog fragment for 1 changed file(s) under src/" in capsys.readouterr().out

    def test_an_untouched_connectors_tree_is_validated_but_not_diffed(
        self, tmp_path, monkeypatch, capsys
    ):
        root = self.repo(tmp_path, monkeypatch)
        write(root / CONNECTORS / "changelog.d", "745.fixed.md", "- a bullet already\n")
        git = FakeGit(git_table(diff=diff_z(("M", "docs/source/index.rst"))))
        assert cf.main(["check"], git) == 1
        assert "✗ 745.fixed.md: a fragment must open with prose" in capsys.readouterr().out
        assert not any(f"{CONNECTORS}/CHANGELOG.md" in " ".join(call) for call in git.calls)

    def test_the_pull_request_creating_a_changelog_needs_no_base_copy(self, tmp_path, monkeypatch):
        root = self.repo(tmp_path, monkeypatch)
        empty = "# Changelog\n\n## [Unreleased]\n"
        (root / CONNECTORS / "CHANGELOG.md").write_text(empty, encoding="utf-8")
        diff = diff_z(
            ("A", f"{CONNECTORS}/CHANGELOG.md"), ("A", f"{CONNECTORS}/changelog.d/README.md")
        )
        git = FakeGit(git_table(diff=diff))
        assert cf.main(["check"], git) == 0
        assert not any(f"{CONNECTORS}/CHANGELOG.md" in " ".join(call) for call in git.calls)

    def test_check_with_a_root_gates_that_tree_alone(self, tmp_path, monkeypatch, capsys):
        root = self.repo(tmp_path, monkeypatch)
        write(root / CONNECTORS / "changelog.d", "745.fixed.md", "a connectors fix.\n")
        diff = diff_z(
            ("M", f"{CONNECTORS}/src/osprey_connectors/b.py"),
            ("A", f"{CONNECTORS}/changelog.d/745.fixed.md"),
        )
        git = FakeGit(self.table(diff))
        assert cf.main(["check", "--root", CONNECTORS], git) == 0
        out = capsys.readouterr().out.splitlines()
        assert out[0] == f"✓ {CONNECTORS}/changelog.d: 1 fragment(s) valid"
        assert not any(line.startswith("✓ changelog.d:") for line in out)

    def test_apply_with_a_root_folds_that_tree_and_names_its_paths(
        self, tmp_path, monkeypatch, capsys
    ):
        root = self.repo(tmp_path, monkeypatch)
        write(root / CONNECTORS / "changelog.d", "745.fixed.md", "a connectors fix.\n")
        assert cf.main(["apply", "--root", CONNECTORS]) == 0
        text = (root / CONNECTORS / "CHANGELOG.md").read_text(encoding="utf-8")
        assert "- a connectors fix. (#745)" in text
        assert "a connectors fix" not in (root / "CHANGELOG.md").read_text(encoding="utf-8")
        assert not (root / CONNECTORS / "changelog.d" / "745.fixed.md").exists()
        out = capsys.readouterr().out
        assert f"stage with: git add -A {CONNECTORS}/changelog.d/ {CONNECTORS}/CHANGELOG.md" in out

    def test_apply_without_a_root_stages_the_framework_paths(self, tmp_path, monkeypatch, capsys):
        root = self.repo(tmp_path, monkeypatch)
        write(root / "changelog.d", "745.fixed.md", "a framework fix.\n")
        assert cf.main(["apply"]) == 0
        assert "stage with: git add -A changelog.d/ CHANGELOG.md" in capsys.readouterr().out

    def test_worktree_counts_an_untracked_connectors_fragment(self, tmp_path, monkeypatch, capsys):
        """The untracked listing reaches every tree's path filter, as the diff does."""
        root = self.repo(tmp_path, monkeypatch)
        write(root / CONNECTORS / "changelog.d", "745.fixed.md", "a connectors fix.\n")
        diff = diff_z(("M", f"{CONNECTORS}/src/osprey_connectors/b.py"))
        assert cf.main(["check"], FakeGit(self.table(diff))) == 1
        capsys.readouterr()
        table = self.table(diff, untracked=f"{CONNECTORS}/changelog.d/745.fixed.md\0")
        assert cf.main(["check", "--worktree"], FakeGit(table)) == 0
        out = capsys.readouterr().out
        assert "✓ changelog gate: changelog.d/745.fixed.md added for 1 changed file(s)" in out


# ---------------------------------------------------------------------------
# The live tree. Everything below reads the real repository and writes nothing.
# ---------------------------------------------------------------------------

#: Surfaces that spell out the whole type vocabulary. A type added to `TYPES`
#: without being documented in both of these is a type nobody knows exists.
VOCABULARY_SURFACES = (
    "changelog.d/README.md",
    "plugins/osprey/skills/contribute/SKILL.md",
)

#: Surfaces that have to send a contributor to the directory. Each one is a
#: place where someone reads "how do I record this change?" and must not be
#: told to edit `## [Unreleased]` by hand.
POINTER_SURFACES = (
    "docs/source/contributing/workflow.rst",
    "CONTRIBUTING.md",
    "scripts/README.md",
    "plugins/osprey/skills/design-philosophy/SKILL.md",
    "plugins/osprey/skills/release/SKILL.md",
)


def _surface_has(text: str, tokens: list[str]) -> bool:
    """True when *text* contains every token in *tokens*."""
    return all(token in text for token in tokens)


class TestLiveTree:
    """The documentation and the vocabulary move in lockstep, or this fails.

    The gate's messages name all seven types; so must the two surfaces a
    contributor actually reads. These assertions derive their expectations
    from `cf.TYPES` rather than repeating it, so adding a type turns into a
    failing test in the same commit instead of a stale README a year later.
    Each one has a negative control, because an assertion over a 200-line
    document passes by accident easily.
    """

    @staticmethod
    def read(relative: str) -> str:
        """Text of a repository file, failing by name when it has moved."""
        path = cf.REPO_ROOT / relative
        assert path.is_file(), f"{relative} is missing"
        return path.read_text(encoding="utf-8")

    @staticmethod
    def vocabulary() -> list[str]:
        """The filename token every type is documented by: `.<type>.md`."""
        return [f".{type_}.md" for type_ in cf.TYPES]

    def test_the_repositorys_own_fragments_validate(self):
        """The directory this branch ships passes its own validator."""
        _, errors = cf.validate_dir(cf.REPO_ROOT / cf.FRAGMENT_DIR)
        assert errors == []
        assert (cf.REPO_ROOT / cf.FRAGMENT_DIR / cf.KEEP).is_file()

    @pytest.mark.parametrize("relative", VOCABULARY_SURFACES)
    def test_a_vocabulary_surface_spells_out_every_type(self, relative):
        assert _surface_has(self.read(relative), self.vocabulary())

    @pytest.mark.parametrize("relative", VOCABULARY_SURFACES)
    def test_dropping_one_type_from_a_vocabulary_surface_would_fail(self, relative):
        text = self.read(relative)
        for token in self.vocabulary():
            assert _surface_has(text.replace(token, ""), self.vocabulary()) is False

    @pytest.mark.parametrize("relative", POINTER_SURFACES)
    def test_a_pointer_surface_sends_the_reader_to_the_directory(self, relative):
        assert _surface_has(self.read(relative), [f"{cf.FRAGMENT_DIR}/"])

    @pytest.mark.parametrize("relative", POINTER_SURFACES)
    def test_dropping_the_directory_from_a_pointer_surface_would_fail(self, relative):
        text = self.read(relative).replace(f"{cf.FRAGMENT_DIR}/", "")
        assert _surface_has(text, [f"{cf.FRAGMENT_DIR}/"]) is False

    def test_the_release_skill_folds_and_counts_what_is_on_disk(self):
        """Step 3 has to run `apply`, and the release has to see the count."""
        tokens = ["changelog_fragments.py apply", "fragment(s) on disk"]
        assert _surface_has(self.read("plugins/osprey/skills/release/SKILL.md"), tokens)

    def test_dropping_either_release_token_would_fail(self):
        text = self.read("plugins/osprey/skills/release/SKILL.md")
        tokens = ["changelog_fragments.py apply", "fragment(s) on disk"]
        for token in tokens:
            assert _surface_has(text.replace(token, ""), tokens) is False


class TestGateDocsNameEveryPrefix:
    """`GATED_PREFIXES` is the one statement of which directories the gate covers.

    A shipped document points at the check, whose verdict names the
    directories. Only a canonical page may list them, and then it lists
    every one: a paragraph that states the rule with a partial list sends a
    contributor past the gate without a fragment, and a second full list is a
    copy that drifts when the gate gains a directory. Each tree's fragment
    directory carries its README, and that README is the tree's canonical page.
    """

    PROSE_SUFFIXES = (".md", ".rst", ".yml", ".yaml")
    COMMENT_SUFFIXES = (".yml", ".yaml")
    CANONICAL_PAGE = f"{cf.FRAGMENT_DIR}/README.md"
    CANONICAL_PAGES = tuple(f"{tree.prefix}{cf.FRAGMENT_DIR}/README.md" for tree in cf.TREES)
    FRAGMENT_DIRS = tuple(f"{tree.prefix}{cf.FRAGMENT_DIR}/" for tree in cf.TREES)

    @staticmethod
    def _tracked_prose() -> list[str]:
        """Tracked documents that describe the tree as it is now.

        Each tree's `CHANGELOG.md` and fragments describe what a past change
        did, so they are left out; each canonical page states the rule and stays.
        """
        cls = TestGateDocsNameEveryPrefix
        changelogs = {f"{tree.prefix}CHANGELOG.md" for tree in cf.TREES}
        kept = []
        for name in tracked_files():
            if not name.endswith(cls.PROSE_SUFFIXES):
                continue
            if name in changelogs:
                continue
            if name.startswith(cls.FRAGMENT_DIRS) and name not in cls.CANONICAL_PAGES:
                continue
            kept.append(name)
        return kept

    @staticmethod
    def _paragraphs(text: str, suffix: str) -> list[tuple[int, str]]:
        """Split *text* on blank lines into `(first line number, paragraph)`.

        In YAML only the comments are prose: a leading `#` and one space are
        stripped, and a bare `#` or a line that is not a comment separates
        paragraphs. In Markdown and
        reStructuredText a fenced block is a command, not a statement of the
        rule, so every line of it separates paragraphs.
        """
        comments = suffix in TestGateDocsNameEveryPrefix.COMMENT_SUFFIXES
        paragraphs: list[tuple[int, str]] = []
        current: list[str] = []
        start = 0
        fenced = False
        for number, raw in enumerate(text.splitlines(), start=1):
            line = raw.strip()
            if comments:
                line = line[1:].removeprefix(" ").strip() if line.startswith("#") else ""
            elif line.startswith("```"):
                fenced = not fenced
                line = ""
            elif fenced:
                line = ""
            if line:
                if not current:
                    start = number
                current.append(line)
            elif current:
                paragraphs.append((start, "\n".join(current)))
                current = []
        if current:
            paragraphs.append((start, "\n".join(current)))
        return paragraphs

    @staticmethod
    def _names(prefix: str, paragraph: str) -> bool:
        """Whether *paragraph* names *prefix* as a bare directory.

        A longer path that merely starts there (`src/osprey/x.py`) names a
        file, not the directory the gate covers.
        """
        return re.search(r"(?<![\w./-])" + re.escape(prefix) + r"(?!\w)", paragraph) is not None

    @classmethod
    def _restates_gate(cls, paragraph: str) -> bool:
        if not re.search(r"changelog|fragment", paragraph, re.IGNORECASE):
            return False
        return any(cls._names(prefix, paragraph) for prefix in cf.GATED_PREFIXES)

    @classmethod
    def _incomplete(cls, paragraph: str) -> bool:
        """A statement of the gate that leaves a gated directory out."""
        return cls._restates_gate(paragraph) and not all(
            cls._names(prefix, paragraph) for prefix in cf.GATED_PREFIXES
        )

    def _statements(self) -> list[tuple[str, str]]:
        """Every tracked paragraph that states the gate, as `(path:line, paragraph)`."""
        found = []
        for name in self._tracked_prose():
            path = cf.REPO_ROOT / name
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for line, paragraph in self._paragraphs(text, path.suffix):
                if self._restates_gate(paragraph):
                    found.append((f"{name}:{line}", paragraph))
        return found

    def test_every_shipped_statement_of_the_gate_names_every_prefix(self):
        offenders = [
            where for where, paragraph in self._statements() if self._incomplete(paragraph)
        ]
        assert offenders == [], (
            f"these paragraphs state the changelog gate without naming every one of "
            f"{', '.join(cf.GATED_PREFIXES)}; point at the check instead: {offenders}"
        )

    @classmethod
    def _outside_canonical(cls, statements: list[tuple[str, str]]) -> list[str]:
        """The `path:line` of each statement that is not on a canonical page."""
        pages = tuple(f"{page}:" for page in cls.CANONICAL_PAGES)
        return [where for where, _ in statements if not where.startswith(pages)]

    def test_only_the_canonical_page_names_a_gated_directory(self):
        offenders = self._outside_canonical(self._statements())
        assert offenders == [], (
            f"these paragraphs list the directories the changelog gate covers; point at "
            f"the check or {self.CANONICAL_PAGE} instead: {offenders}"
        )

    def flagged(self, text: str, suffix: str = ".md") -> list[int]:
        return [line for line, para in self._paragraphs(text, suffix) if self._incomplete(para)]

    def test_scanner_flags_a_two_prefix_statement(self):
        two = "A PR that touches `src/` or `packages/` needs a changelog fragment."
        assert self.flagged(two) == [1]
        wrapped = "Intro.\n\nA PR that touches `src/` or\n`packages/` needs a fragment."
        assert self.flagged(wrapped) == [3]
        comment = "steps:\n  - name: guard\n    # First.\n    #\n    # " + two + "\n"
        assert self.flagged(comment, ".yml") == [5]

        three = "A PR that touches `src/`, `packages/` or `plugins/` needs a changelog fragment."
        assert self.flagged(three) == []
        assert self.flagged("Source lives under `src/` and `packages/`.") == []
        assert self.flagged("The changelog names `src/osprey/x.py` among its files.") == []
        assert self.flagged("The fragment for `plugins/osprey/` work is internal.") == []
        fenced = "Run it:\n\n```bash\n# src/ or packages/ needs a changelog fragment\n```\n"
        assert self.flagged(fenced) == []
        assert self.flagged("The changelog check.\n\nReport `src/` and `packages/` apart.") == []
        keys = "- name: changelog guard\n  paths:\n    - src/\n    - packages/\n"
        assert self.flagged(keys, ".yml") == []

        listed = [
            ("CONTRIBUTING.md:3", three),
            (f"{self.CANONICAL_PAGE}:5", three),
            (f"{CONNECTORS}/{self.CANONICAL_PAGE}:13", three),
        ]
        assert self._outside_canonical(listed) == ["CONTRIBUTING.md:3"]
