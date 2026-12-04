"""Network-free Markdown link-checker contract tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tools.markdown_links import check_links, destinations, main, tracked_markdown


def _write(root: Path, relative: str, content: str) -> None:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def test_inline_and_reference_links_resolve_without_network(tmp_path: Path) -> None:
    _write(tmp_path, "docs/README.md", "# Source\n")
    _write(tmp_path, "deploy/example/page.md", "# Deployment\n")
    _write(
        tmp_path,
        "docs/start.md",
        "[Source](README.md#section) ![image](../deploy/example/page.md)\n"
        '[reference]: <README.md> "description"\n'
        "[Web](https://example.invalid/path) [Mail](mailto:x@example.invalid)\n",
    )
    checked, problems = check_links(tmp_path, (Path("docs/start.md"),))
    assert checked == 3
    assert problems == []


def test_broken_link_outside_docs_is_checked(tmp_path: Path) -> None:
    _write(tmp_path, "deploy/example/page.md", "[Missing](../../docs/missing.md)\n")
    count, errors = check_links(tmp_path, (Path("deploy/example/page.md"),))
    assert count == 1
    assert len(errors) == 1
    assert errors[0].reason == "missing local target"
    assert errors[0].line == 1


def test_code_fences_inline_code_and_html_comments_are_not_links() -> None:
    markdown = (
        "[Actual](real.md) ` [code](missing.md) `\n"
        "```md\n[fenced](missing.md)\n```\n"
        "<!--\n[comment](missing.md)\n-->\n"
        "<!-- [inline comment](missing.md) --> [Second](next.md)\n"
        "~~~\n[fenced](missing.md)\n~~~\n"
    )
    # CommonMark treats the entire line beginning with <!-- as raw HTML.
    assert destinations(markdown) == [(1, "real.md")]


def test_nested_parentheses_and_escaped_parens_in_path(tmp_path: Path) -> None:
    _write(tmp_path, "docs/name(v2).md", "# Valid\n")
    _write(tmp_path, "docs/main.md", "[A](name(v2).md) [B](name\\(v2\\).md)\n")
    count, errors = check_links(tmp_path, (Path("docs/main.md"),))
    assert count == 2
    assert errors == []


def test_traversal_and_unsafe_schemes_fail_closed(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "deploy/example/page.md",
        "[Escape](../../../outside.md) [Absolute](/etc/passwd) "
        "[Script](javascript:alert(1))\n",
    )
    count, errors = check_links(tmp_path, (Path("deploy/example/page.md"),))
    assert count == 2
    assert [error.reason for error in errors] == [
        "path escapes checkout",
        "absolute local path",
        "unsupported URI scheme",
    ]


def test_nonexistent_tracked_markdown_fails_closed(tmp_path: Path) -> None:
    checked, problems = check_links(tmp_path, (Path("missing.md"),))
    assert checked == 0
    assert problems[0].reason == "unreadable Markdown"


def test_markdown_source_outside_checkout_is_never_read(tmp_path: Path) -> None:
    checked, problems = check_links(tmp_path, (Path("../outside.md"),))
    assert checked == 0
    assert problems[0].reason == "source escapes checkout"


def test_tracked_files_include_external_docs_and_active_specs_without_untracked(
    tmp_path: Path,
) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for path in ("README.md", "deploy/example/page.md", "docs/specs/current.md"):
        _write(tmp_path, path, "# Test\n")
    _write(tmp_path, "docs/untracked.md", "# Untracked\n")
    subprocess.run(
        ["git", "add", "README.md", "deploy", "docs/specs"],
        cwd=tmp_path,
        check=True,
    )
    assert tracked_markdown(tmp_path) == (
        Path("README.md"),
        Path("deploy/example/page.md"),
        Path("docs/specs/current.md"),
    )
    assert main(["--root", str(tmp_path), "--check"]) == 0


def test_empty_repo_does_not_claim_success(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    with pytest.raises(ValueError, match="no tracked Markdown"):
        tracked_markdown(tmp_path)


def test_multiline_inline_code_does_not_create_links() -> None:
    assert destinations("`literal\n[Missing](missing.md)\n`\n") == []


def test_indented_code_is_excluded_but_paragraph_continuation_is_not() -> None:
    assert destinations("    [literal](missing.md)\n") == []
    assert destinations("Paragraph\n    [real](present.md)\n") == [(2, "present.md")]


def test_nested_bracket_labels_detect_the_outer_link() -> None:
    assert destinations("[outer [inner]](missing.md)\n") == [(1, "missing.md")]


def test_data_url_is_not_whitelisted(tmp_path: Path) -> None:
    _write(tmp_path, "README.md", "[payload](data:text/plain,hello)\n")
    count, problems = check_links(tmp_path, (Path("README.md"),))
    assert count == 0
    assert [problem.reason for problem in problems] == ["unsupported URI scheme"]


def test_plain_unclosed_link_is_not_considered_valid_markdown() -> None:
    assert destinations("[link](missing.md\n") == []


def test_quoted_indented_code_and_quoted_fence_are_literal() -> None:
    assert destinations(">     [literal](missing.md)\n") == []
    assert destinations("> Example\n>     [real](present.md)\n") == [(2, "present.md")]
    assert destinations("> ```md\n> [literal](missing.md)\n> ```\n") == []


def test_raw_html_block_is_not_interpreted_as_markdown_links() -> None:
    assert destinations("<div>\n[missing](missing.md)\n</div>\n") == []
    html = "<div>\n[missing](missing.md)\n\n[real](present.md)\n"
    assert destinations(html) == [(4, "present.md")]
    assert destinations("<https://example.org> [real](present.md)\n") == [
        (1, "present.md")
    ]


def test_blockquote_link_and_html_tag_following_blank_line() -> None:
    assert destinations("> [real](present.md)\n") == [(1, "present.md")]
    assert destinations(
        "<pre>\n[missing](missing.md)\n</pre>\n[real](present.md)\n"
    ) == [(4, "present.md")]


def test_html_inline_tag_does_not_hide_following_link() -> None:
    assert destinations("Use <b>text</b> [real](present.md)\n") == [(1, "present.md")]


def test_html_comment_at_block_start_swallows_same_line_markdown() -> None:
    assert destinations("<!-- comment --> [not-link](missing.md)\n") == []
    assert destinations("before <!-- comment --> [real](present.md)\n") == [
        (1, "present.md")
    ]
    assert destinations("<!-- comment -->\n[real](present.md)\n") == [(2, "present.md")]


def test_type_seven_inline_html_not_block_if_interrupts_paragraph() -> None:
    assert destinations("Before\n<span>\n[real](present.md)\n</span>\n") == [
        (3, "present.md")
    ]
    assert destinations("<span>\n[not-link](missing.md)\n</span>\n") == []


@pytest.mark.parametrize("marker", ["-", "*", "+", "1.", "12.", "1)"])
def test_list_marker_indented_code_is_not_a_link(marker: str) -> None:
    assert destinations(f"{marker}     [literal](missing.md)\n") == []
    assert destinations(f"{marker}    [real](present.md)\n") == [(1, "present.md")]


def test_blank_line_ends_paragraph_and_code_span() -> None:
    # Unlike a single soft line break, the blank line ends the inline block.
    assert destinations("`\n[real](present.md)\n\n`\n") == [(2, "present.md")]


@pytest.mark.parametrize("marker", ["-", "1.", "12."])
def test_tab_indented_list_code_respects_visual_columns(marker: str) -> None:
    assert destinations(f"{marker}\t\t[literal](missing.md)\n") == []
    assert destinations(f"{marker}\t[real](present.md)\n") == [(1, "present.md")]


@pytest.mark.parametrize("marker", ["0.", "2.", "12.", "999."])
def test_non_one_ordered_marker_cannot_interrupt_paragraph(marker: str) -> None:
    assert destinations(f"Before\n{marker}     [real](present.md)\n") == [
        (2, "present.md")
    ]


def test_one_ordered_marker_may_interrupt_paragraph_as_code() -> None:
    assert destinations("Before\n001.     [literal](missing.md)\n") == []


@pytest.mark.parametrize(
    "tag", ["base", "head", "title", "colgroup", "link", "search", "track"]
)
def test_commonmark_type_six_html_tags_interrupt_paragraph(tag: str) -> None:
    assert destinations(f"Before\n<{tag}>\n[literal](missing.md)\n\n") == []


def test_nested_link_does_not_create_spurious_outer_destination() -> None:
    source = "[outer [inner](https://example.invalid)](missing.md) [ok](good.md)"
    assert destinations(source) == [(1, "https://example.invalid"), (1, "good.md")]


def test_image_inside_link_is_not_an_invalid_nested_link() -> None:
    assert destinations("[outer ![image](img.png)](page.md)") == [
        (1, "img.png"),
        (1, "page.md"),
    ]


def test_escaped_ascii_punctuation_targets_literal_filenames(tmp_path: Path) -> None:
    for name in ("foo#bar.md", "foo?bar.md", "foo%20.md", "foo!.md"):
        _write(tmp_path, f"docs/{name}", "# File\n")
    _write(
        tmp_path,
        "docs/README.md",
        "[A](foo\\#bar.md) [B](foo\\?bar.md) [C](foo\\%20.md) [D](foo\\!.md)\n",
    )
    count, errors = check_links(tmp_path, (Path("docs/README.md"),))
    assert count == 4
    assert errors == []


def test_image_alt_does_not_activate_nested_link() -> None:
    assert destinations("![alt [inner](missing.md)](image.png)") == [(1, "image.png")]


def test_local_link_diagnostics_preserve_source_order() -> None:
    assert destinations("[z](z.md) [a](a.md)") == [
        (1, "z.md"),
        (1, "a.md"),
    ]


@pytest.mark.parametrize(
    "title",
    [
        "(description)",
        r"(escaped \) delimiter)",
        r'"escaped \" delimiter"',
        r"'escaped \' delimiter'",
    ],
)
def test_valid_titled_links_check_missing_and_unsafe_targets(
    tmp_path: Path, title: str
) -> None:
    _write(
        tmp_path,
        "README.md",
        f"[Missing](missing.md {title})\n[Unsafe](javascript:alert(1) {title})\n",
    )
    count, problems = check_links(tmp_path, (Path("README.md"),))
    assert count == 1
    assert [(problem.line, problem.reason) for problem in problems] == [
        (1, "missing local target"),
        (2, "unsupported URI scheme"),
    ]


def test_parenthesized_title_resolves_angle_destination(tmp_path: Path) -> None:
    _write(tmp_path, "with space.md", "# Target\n")
    _write(tmp_path, "README.md", "[Link](<with space.md> (title))\n")
    assert check_links(tmp_path, (Path("README.md"),)) == (1, [])


@pytest.mark.parametrize(
    "text",
    [
        "[link](missing.md (nested (title)))",
        "[link](missing.md (unclosed)",
        "[link](<missing.md>(no separator))",
    ],
)
def test_malformed_parenthesized_titles_are_not_links(text: str) -> None:
    assert destinations(text) == []


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            '[ok](README.md "literal [not link](missing.md)")',
            [(1, "README.md")],
        ),
        (
            "[ok](README.md 'literal [not link](javascript:alert(1))')",
            [(1, "README.md")],
        ),
        (
            r'[ok](README.md "escaped \"quote\" [not link](missing.md)") '
            "[next](AGENTS.md)",
            [(1, "README.md"), (1, "AGENTS.md")],
        ),
        (
            '[ok](README.md "literal [not link](missing.md)")\n[next](AGENTS.md)',
            [(1, "README.md"), (2, "AGENTS.md")],
        ),
        (
            '![image](img.png "literal [not link](missing.md)") [next](AGENTS.md)',
            [(1, "img.png"), (1, "AGENTS.md")],
        ),
        (
            '[outer [inner](real.md "literal [not link](missing.md)")](outer.md)',
            [(1, "real.md")],
        ),
        (
            '[ok](README.md "title\n[reference]: missing.md\n")\n[next](AGENTS.md)',
            [(1, "README.md"), (4, "AGENTS.md")],
        ),
        (
            '[bad](README.md "unclosed [real](AGENTS.md)',
            [(1, "AGENTS.md")],
        ),
        (
            "[bad](\n\n[real](AGENTS.md))",
            [(3, "AGENTS.md")],
        ),
        (
            "[bad](foo(bar [real](AGENTS.md)))",
            [(1, "AGENTS.md")],
        ),
        (
            "[bad](<path\n[real](AGENTS.md)>)",
            [(2, "AGENTS.md")],
        ),
        (
            '[ok](README.md "title")\n\n[reference]: AGENTS.md',
            [(1, "README.md"), (3, "AGENTS.md")],
        ),
        (
            "[ok](<name [literal](path).md>) [next](AGENTS.md)",
            [(1, "name [literal](path).md"), (1, "AGENTS.md")],
        ),
        (
            r"[ok](<name\>literal.md>) [next](AGENTS.md)",
            [(1, r"name\>literal.md"), (1, "AGENTS.md")],
        ),
    ],
)
def test_inline_link_consumes_destination_and_literal_title(
    source: str, expected: list[tuple[int, str]]
) -> None:
    assert destinations(source) == expected


def test_invalid_backtick_fence_cannot_hide_link() -> None:
    assert destinations(" ```bad`info\n[real](missing.md)\n") == [(2, "missing.md")]


@pytest.mark.parametrize("marker", ["```", "~~~"])
def test_non_ascii_space_does_not_end_fence(marker: str) -> None:
    source = (
        f"{marker}md\n{marker}\u00a0\n[literal](missing.md)\n"
        f"{marker}\n[real](README.md)\n"
    )
    assert destinations(source) == [(5, "README.md")]


def test_tilde_fence_info_with_backtick_is_valid() -> None:
    assert destinations(
        "~~~bad`info\n[literal](missing.md)\n~~~\t \n[real](README.md)"
    ) == [(4, "README.md")]


@pytest.mark.parametrize(
    "source",
    [
        "![unfinished\n\n[real](missing.md (title))",
        "![unfinished\n# heading\n[real](missing.md)",
        "![unfinished [real](missing.md)",
        "![unfinished [real](missing.md)]",
        "![unfinished ![real](missing.md)",
    ],
)
def test_unclosed_or_nonlink_image_label_cannot_hide_real_target(
    tmp_path: Path, source: str
) -> None:
    _write(tmp_path, "README.md", source)
    checked, problems = check_links(tmp_path, (Path("README.md"),))
    assert checked == 1
    assert [(p.target, p.reason) for p in problems] == [
        ("missing.md", "missing local target")
    ]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("![description [literal](missing.md)](image.png)", [(1, "image.png")]),
        ("![outer ![inner](inner.png)](outer.png)", [(1, "outer.png")]),
        ("[outer ![inner](inner.png)](outer.md)", [(1, "inner.png"), (1, "outer.md")]),
        ("![description\n[inside](missing.md)](image.png)", [(2, "image.png")]),
        ("![outer ![unfinished [real](missing.md)]", [(1, "missing.md")]),
    ],
)
def test_only_a_recognized_image_consumes_nested_targets(
    source: str, expected: list[tuple[int, str]]
) -> None:
    assert destinations(source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "![unfinished\n\n[real](missing.md)](ignored.png)",
            [(3, "missing.md")],
        ),
        (
            "![unfinished\n# heading\n[real](missing.md)](ignored.png)",
            [(3, "missing.md")],
        ),
        (
            "[outer ![unfinished [real](missing.md)] text](outer.md)",
            [(1, "missing.md")],
        ),
        (
            "[outer ![description [literal](missing.md)](image.png)](outer.md)",
            [(1, "image.png"), (1, "outer.md")],
        ),
        (
            "![description [literal](missing.md)][pic]\n\n[PIC]: image.png",
            [(3, "image.png")],
        ),
        (
            "![unfinished [real](missing.md)][undefined]",
            [(1, "missing.md")],
        ),
        (
            '[ok](README.md "title\n[pic]: ignored.png\n")\n\n'
            "![unfinished [real](missing.md)][pic]",
            [(1, "README.md"), (5, "missing.md")],
        ),
    ],
)
def test_image_boundaries_and_reference_controls(
    source: str, expected: list[tuple[int, str]]
) -> None:
    assert destinations(source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("![unfinished\n- [real](missing.md)](ignored.png)", [(2, "missing.md")]),
        ("![unfinished\n1. [real](missing.md)](ignored.png)", [(2, "missing.md")]),
        ("![unfinished\n---\n[real](missing.md)](ignored.png)", [(3, "missing.md")]),
        ("![unfinished\n===\n[real](missing.md)](ignored.png)", [(3, "missing.md")]),
        ("![unfinished\n> [real](missing.md)](ignored.png)", [(2, "missing.md")]),
        ("![description\n2. [inside](missing.md)](image.png)", [(2, "image.png")]),
        ("> ![description\n> [inside](missing.md)](image.png)", [(2, "image.png")]),
    ],
)
def test_image_label_does_not_cross_other_block_boundaries(
    source: str, expected: list[tuple[int, str]]
) -> None:
    assert destinations(source) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (r"\<!-- [real](missing.md)", [(1, "missing.md")]),
        (
            r"before \<!-- [real](missing.md) --> [next](present.md)",
            [(1, "missing.md"), (1, "present.md")],
        ),
        (
            r"before \\<!-- [literal](missing.md) --> [next](present.md)",
            [(1, "present.md")],
        ),
        (
            r"\<!-- [real](missing.md) <!-- [literal](ignored.md) -->",
            [(1, "missing.md")],
        ),
    ],
)
def test_escaped_html_comment_opener_is_literal(
    source: str, expected: list[tuple[int, str]]
) -> None:
    assert destinations(source) == expected


@pytest.mark.parametrize("separator", ["\x0b", "\x0c", "\x85", "\u2028", "\u2029"])
def test_nonphysical_separator_cannot_open_fence_or_reference(separator: str) -> None:
    assert destinations(f"text{separator}```\n[real](missing.md)") == [
        (2, "missing.md")
    ]
    assert destinations(f"text{separator}[ref]: missing.md") == []


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"])
def test_physical_line_endings_have_identical_link_locations(newline: str) -> None:
    source = newline.join(
        ["[first](one.md)", "", "[ref]: two.md", "", "[last](three.md)"]
    )
    assert destinations(source) == [(1, "one.md"), (3, "two.md"), (5, "three.md")]
