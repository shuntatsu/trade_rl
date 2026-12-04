"""Network-free oracles for section routing; no Claude host or market data."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.agent_docs_context import SECTION_GROUPS, render, split_sections

ROOT = Path(__file__).resolve().parents[2]


def _fixture() -> str:
    headings = dict.fromkeys(
        name for group in SECTION_GROUPS.values() for name in group
    )
    return "# Canonical instructions\n\n" + "".join(
        f"## {name}\nmarker for {name}\n\n" for name in headings
    )


def test_single_topic_keeps_original_section_order_and_text() -> None:
    original = _fixture()
    preamble, sections = split_sections(original)
    selected = set(SECTION_GROUPS["core"] + SECTION_GROUPS["claude"])
    expected = preamble + "".join(
        chunk for heading, chunk in sections.items() if heading in selected
    )
    assert render(original, ("claude", "core")) == expected
    assert render(original, ("all",)) == original
    assert len(render(original, ("core",))) < len(original)


def test_unknown_or_missing_section_fails_closed() -> None:
    original = _fixture()
    with pytest.raises(ValueError, match="unmapped sections"):
        split_sections(original + "## New permanent rule\nDo not drop me.\n")
    with pytest.raises(ValueError, match="missing sections"):
        split_sections(
            original.replace("## Agent Eval protocol\n", "### Agent Eval protocol\n")
        )
    with pytest.raises(ValueError, match="duplicate section"):
        split_sections(original + "## 目的\nDuplicate.\n")


def test_fenced_code_heading_is_not_a_routing_boundary() -> None:
    original = _fixture().replace(
        "marker for 目的",
        "marker for 目的\n```bash\n## Not a heading\n```",
    )
    assert split_sections(original)
    assert "## Not a heading" in render(original, ("core",))


def test_rejects_accidental_all_plus_topic() -> None:
    with pytest.raises(ValueError, match="alone"):
        render(_fixture(), ("all", "core"))


def test_actual_contract_is_covered_and_core_is_reduced() -> None:
    source = (ROOT / "docs" / "AGENTS.md").read_text(encoding="utf-8")
    assert render(source, ("all",)) == source
    core = render(source, ("core",))
    assert len(core) < len(source)
    assert "tested PR head contains current `main`" in core
    assert "source-packet" in render(source, ("tooling",))
    assert "G0" in core


def test_rejects_unclosed_fence_masquerading_as_sections() -> None:
    original = _fixture()
    with pytest.raises(ValueError, match="unclosed"):
        split_sections(original.replace("## 目的\n", "## 目的\n```\n"))


def test_specialist_topic_always_includes_common_safety_rules() -> None:
    original = _fixture()
    specialist = render(original, ("claude",))
    assert specialist == render(original, ("core", "claude"))
    assert "## Git / PR integration safety" in specialist
    assert "## Research Assurance Gate (#687)" in specialist


def test_indented_open_fence_hides_inside_atx_heading() -> None:
    source = _fixture().replace(
        "marker for 目的",
        "marker for 目的\n   ```markdown\n## Not a real section\n   ```",
    )
    assert "## Not a real section" in render(source, ("core",))


def test_indented_close_fence_reveals_following_sections() -> None:
    source = _fixture().replace(
        "marker for 目的",
        "marker for 目的\n```markdown\ntext\n   ```",
    )
    assert render(source, ("all",)) == source


def test_indented_and_tabbed_atx_heading_are_valid() -> None:
    source = (
        _fixture()
        .replace("## 目的\n", "  ##\t目的\n")
        .replace("## 読む順序\n", "   ## 読む順序\n")
    )
    assert render(source, ("all",)) == source


def test_terminal_unclosed_fence_cannot_hide_new_section() -> None:
    source = _fixture() + "\n```markdown\n## New mandatory rule\n"
    with pytest.raises(ValueError, match="unclosed"):
        split_sections(source)


def test_terminal_closed_fence_is_still_allowed() -> None:
    source = _fixture() + "\n```markdown\n## Not a section\n```\n"
    assert render(source, ("all",)) == source


def test_html_comment_cannot_satisfy_required_section() -> None:
    source = _fixture().replace(
        "## Agent Eval protocol\n",
        "<!--\n## Agent Eval protocol\n-->\n",
    )
    with pytest.raises(ValueError, match="missing sections"):
        split_sections(source)


def test_terminal_unclosed_comment_cannot_hide_new_policy() -> None:
    source = _fixture() + "<!--\n## New mandatory rule\n"
    with pytest.raises(ValueError, match="unclosed HTML comment"):
        split_sections(source)


def test_html_comment_inside_fence_does_not_change_routing() -> None:
    source = _fixture().replace(
        "marker for 目的",
        "marker for 目的\n```markdown\n<!--\n## Not a heading\n```",
    )
    assert render(source, ("all",)) == source


def test_single_line_comment_and_inline_marker_are_allowed() -> None:
    source = _fixture().replace("## 目的\n", "<!-- a comment -->\n## 目的\n")
    source = source.replace(
        "marker for 目的", "`<!--` should stay inline\nmarker for 目的"
    )
    assert render(source, ("all",)) == source


def test_backtick_in_fence_info_cannot_hide_unknown_heading() -> None:
    source = _fixture() + "\n```bad`info\n## New mandatory rule\n```\n"
    with pytest.raises(ValueError, match="unclosed"):
        split_sections(source)


def test_invalid_backtick_fence_opener_is_ordinary_text() -> None:
    source = _fixture().replace("marker for 目的", "marker for 目的\n```bad`info")
    assert render(source, ("all",)) == source


def test_non_ascii_space_cannot_close_fence() -> None:
    source = _fixture() + "\n```markdown\ntext\n```\u00a0\n"
    with pytest.raises(ValueError, match="unclosed"):
        split_sections(source)


def test_tilde_fence_info_may_contain_backtick() -> None:
    source = _fixture() + "\n~~~example`info\n## Not a heading\n~~~\t \n"
    assert render(source, ("all",)) == source


def test_invalid_backtick_info_exposes_unknown_section() -> None:
    source = _fixture() + "\n```bad`info\n## New mandatory rule\n"
    with pytest.raises(ValueError, match="unmapped sections.*New mandatory rule"):
        split_sections(source)


@pytest.mark.parametrize("marker", ("```", "~~~"))
def test_non_ascii_space_does_not_end_fence_before_real_close(marker: str) -> None:
    source = (
        _fixture() + f"\n{marker}markdown\n{marker}\u00a0\n## Not a heading\n{marker}\n"
    )
    assert render(source, ("all",)) == source


def test_non_ascii_space_cannot_close_tilde_fence() -> None:
    source = _fixture() + "\n~~~markdown\ntext\n~~~\u00a0\n"
    with pytest.raises(ValueError, match="unclosed"):
        split_sections(source)


_NONPHYSICAL_LINE_SEPARATORS = (
    "\v",
    "\f",
    "\x1c",
    "\x1d",
    "\x1e",
    "\x85",
    "\u2028",
    "\u2029",
)


@pytest.mark.parametrize("separator", _NONPHYSICAL_LINE_SEPARATORS)
def test_non_markdown_line_break_does_not_create_heading(separator: str) -> None:
    source = _fixture().replace(
        "marker for 目的", f"marker for 目的{separator}## Not a section"
    )
    assert render(source, ("all",)) == source
    assert f"{separator}## Not a section" in render(source, ("core",))


@pytest.mark.parametrize("separator", _NONPHYSICAL_LINE_SEPARATORS)
def test_non_markdown_line_break_cannot_satisfy_required_heading(
    separator: str,
) -> None:
    source = _fixture().replace(
        "## Agent Eval protocol\n", f"ordinary text{separator}## Agent Eval protocol\n"
    )
    with pytest.raises(ValueError, match="missing sections"):
        split_sections(source)


@pytest.mark.parametrize("newline", ("\n", "\r\n", "\r"))
def test_markdown_physical_line_endings_preserve_source(newline: str) -> None:
    source = _fixture().replace("\n", newline)
    assert render(source, ("all",)) == source
    preamble, sections = split_sections(source)
    assert preamble + "".join(sections.values()) == source


@pytest.mark.parametrize("separator", _NONPHYSICAL_LINE_SEPARATORS)
def test_nonphysical_separator_cannot_open_comment_or_fence(separator: str) -> None:
    for marker in ("<!--", "~~~"):
        source = _fixture().replace(
            "marker for 目的", f"marker for 目的{separator}{marker}"
        )
        assert render(source, ("all",)) == source
        assert f"{separator}{marker}" in render(source, ("core",))


@pytest.mark.parametrize("separator", _NONPHYSICAL_LINE_SEPARATORS)
def test_nonphysical_separator_cannot_close_unclosed_fence(separator: str) -> None:
    source = _fixture() + f"\n~~~markdown\nordinary text{separator}~~~\n"
    with pytest.raises(ValueError, match="unclosed Markdown code fence"):
        split_sections(source)


def test_retired_topic_is_not_routed() -> None:
    with pytest.raises(ValueError, match="unknown topic"):
        render(_fixture(), ("guide",))
