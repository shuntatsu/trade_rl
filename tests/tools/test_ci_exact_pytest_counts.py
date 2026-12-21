"""Regression oracles for exact pytest count gates on optional platforms."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from tools.ci_exact_pytest_counts import require_exact_junit_tests


def _report(
    tmp_path: Path,
    *,
    tests: int = 2,
    skipped: int = 0,
    failures: int = 0,
    errors: int = 0,
    cases: int | None = None,
    hidden_skip: bool = False,
) -> Path:
    root = ET.Element("testsuites")
    suite = ET.SubElement(
        root,
        "testsuite",
        tests=str(tests),
        skipped=str(skipped),
        failures=str(failures),
        errors=str(errors),
    )
    for index in range(tests if cases is None else cases):
        case = ET.SubElement(suite, "testcase", name=f"case_{index}")
        if index < skipped or (index == 0 and hidden_skip):
            ET.SubElement(case, "skipped")
    path = tmp_path / "cases.xml"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def test_exact_two_passed_cases_are_accepted(tmp_path: Path) -> None:
    require_exact_junit_tests(_report(tmp_path), expected_tests=2)


@pytest.mark.parametrize(
    ("tests", "skipped", "failures", "errors", "cases", "hidden_skip"),
    [
        (2, 2, 0, 0, None, False),  # pytest returns success for all-skipped
        (2, 1, 0, 0, None, False),
        (2, 0, 1, 0, None, False),
        (2, 0, 0, 1, None, False),
        (0, 0, 0, 0, None, False),
        (1, 0, 0, 0, None, False),
        (2, 0, 0, 0, 1, False),  # forged/incomplete count metadata
        (2, 0, 0, 0, None, True),  # inconsistent testcase contents
    ],
)
def test_missing_skipped_or_failed_cases_are_rejected(
    tmp_path: Path,
    tests: int,
    skipped: int,
    failures: int,
    errors: int,
    cases: int | None,
    hidden_skip: bool,
) -> None:
    report = _report(
        tmp_path,
        tests=tests,
        skipped=skipped,
        failures=failures,
        errors=errors,
        cases=cases,
        hidden_skip=hidden_skip,
    )
    with pytest.raises(ValueError):
        require_exact_junit_tests(report, expected_tests=2)


def test_duplicate_case_identity_cannot_substitute_for_second_platform_test(
    tmp_path: Path,
) -> None:
    report = _report(tmp_path, tests=2)
    doc = ET.parse(report)
    cases = doc.getroot().findall("testsuite/testcase")
    cases[0].set("classname", "tests.platform")
    cases[1].set("classname", "tests.platform")
    cases[1].set("name", cases[0].get("name", ""))
    doc.write(report, encoding="utf-8", xml_declaration=True)
    with pytest.raises(ValueError, match="duplicate testcase"):
        require_exact_junit_tests(report, expected_tests=2)


def test_distinct_classes_can_have_the_same_case_name(tmp_path: Path) -> None:
    report = _report(tmp_path, tests=2)
    doc = ET.parse(report)
    cases = doc.getroot().findall("testsuite/testcase")
    cases[0].set("classname", "tests.platform_a")
    cases[1].set("classname", "tests.platform_b")
    cases[1].set("name", cases[0].get("name", ""))
    doc.write(report, encoding="utf-8", xml_declaration=True)
    require_exact_junit_tests(report, expected_tests=2)


def test_missing_case_identity_is_rejected(tmp_path: Path) -> None:
    report = _report(tmp_path, tests=2)
    doc = ET.parse(report)
    first = doc.getroot().find("testsuite/testcase")
    assert first is not None
    first.attrib.pop("name")
    doc.write(report, encoding="utf-8", xml_declaration=True)
    with pytest.raises(ValueError, match="missing testcase identity"):
        require_exact_junit_tests(report, expected_tests=2)


def test_whitespace_only_case_name_is_rejected(tmp_path: Path) -> None:
    report = _report(tmp_path, tests=2)
    doc = ET.parse(report)
    case = doc.getroot().find("testsuite/testcase")
    assert case is not None
    case.set("name", "   ")
    doc.write(report, encoding="utf-8", xml_declaration=True)
    with pytest.raises(ValueError, match="missing testcase identity"):
        require_exact_junit_tests(report, expected_tests=2)


def test_missing_and_malformed_reports_are_rejected(tmp_path: Path) -> None:
    absent = tmp_path / "absent.xml"
    with pytest.raises(ValueError):
        require_exact_junit_tests(absent, expected_tests=2)
    malformed = tmp_path / "malformed.xml"
    malformed.write_text("<testsuites>", encoding="utf-8")
    with pytest.raises(ValueError):
        require_exact_junit_tests(malformed, expected_tests=2)


def test_invalid_expected_count_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        require_exact_junit_tests(_report(tmp_path), expected_tests=0)


def test_full_history_count_accepts_four_real_cases(tmp_path: Path) -> None:
    require_exact_junit_tests(_report(tmp_path, tests=4, cases=4), expected_tests=4)


def test_full_history_count_rejects_declaration_without_cases(tmp_path: Path) -> None:
    # A four-count suite with zero testcase records fooled the former inline
    # check; the shared validator requires actual executed testcase elements.
    with pytest.raises(ValueError, match="testcase count"):
        require_exact_junit_tests(_report(tmp_path, tests=4, cases=0), expected_tests=4)


@pytest.mark.parametrize("location", ["wrapper", "suite", "case"])
def test_nested_suite_cannot_hide_failed_test(tmp_path: Path, location: str) -> None:
    report = _report(tmp_path)
    doc = ET.parse(report)
    root = doc.getroot()
    suite = root.find("testsuite")
    assert suite is not None
    case = suite.find("testcase")
    assert case is not None
    parent = (
        ET.SubElement(root, "unexpected")
        if location == "wrapper"
        else {"suite": suite, "case": case}[location]
    )
    hidden = ET.SubElement(parent, "testsuite", tests="1", failures="1")
    ET.SubElement(ET.SubElement(hidden, "testcase", name="hidden"), "failure")
    doc.write(report, encoding="utf-8", xml_declaration=True)
    with pytest.raises(ValueError, match="testsuite"):
        require_exact_junit_tests(report, expected_tests=2)


def test_nested_testcase_cannot_hide_failed_test(tmp_path: Path) -> None:
    report = _report(tmp_path)
    doc = ET.parse(report)
    case = doc.getroot().find("testsuite/testcase")
    assert case is not None
    ET.SubElement(ET.SubElement(case, "testcase", name="hidden"), "failure")
    doc.write(report, encoding="utf-8", xml_declaration=True)
    with pytest.raises(ValueError, match="testcase count"):
        require_exact_junit_tests(report, expected_tests=2)


@pytest.mark.parametrize("outcome", ["failure", "error", "skipped"])
def test_nested_outcome_cannot_be_ignored(tmp_path: Path, outcome: str) -> None:
    report = _report(tmp_path)
    doc = ET.parse(report)
    case = doc.getroot().find("testsuite/testcase")
    assert case is not None
    ET.SubElement(ET.SubElement(case, "unexpected"), outcome)
    doc.write(report, encoding="utf-8", xml_declaration=True)
    with pytest.raises(ValueError, match="skipped or failed"):
        require_exact_junit_tests(report, expected_tests=2)


def test_direct_suite_and_escaped_output_are_accepted(tmp_path: Path) -> None:
    report = _report(tmp_path)
    suite = ET.parse(report).getroot().find("testsuite")
    assert suite is not None
    case = suite.find("testcase")
    assert case is not None
    ET.SubElement(case, "system-out").text = "<failure>just captured text</failure>"
    ET.ElementTree(suite).write(report, encoding="utf-8", xml_declaration=True)
    require_exact_junit_tests(report, expected_tests=2)


@pytest.mark.parametrize(
    "tag", ["failure", "error", "skipped", "testsuite", "testcase"]
)
def test_namespaced_elements_cannot_hide_additional_outcomes(
    tmp_path: Path, tag: str
) -> None:
    report = _report(tmp_path)
    doc = ET.parse(report)
    case = doc.getroot().find("testsuite/testcase")
    assert case is not None
    ET.SubElement(case, f"{{urn:unexpected}}{tag}")
    doc.write(report, encoding="utf-8", xml_declaration=True)
    with pytest.raises(ValueError, match="namespace"):
        require_exact_junit_tests(report, expected_tests=2)


def test_namespaced_counter_cannot_conflict_with_pytest_counter(
    tmp_path: Path,
) -> None:
    report = _report(tmp_path)
    doc = ET.parse(report)
    suite = doc.getroot().find("testsuite")
    assert suite is not None
    suite.set("{urn:unexpected}failures", "1")
    doc.write(report, encoding="utf-8", xml_declaration=True)
    with pytest.raises(ValueError, match="namespace"):
        require_exact_junit_tests(report, expected_tests=2)


@pytest.mark.parametrize(
    "attributes",
    [
        {"tests": "3"},
        {"tests": "0"},
        {"failures": "1"},
        {"errors": "1"},
        {"skipped": "1"},
        {"tests": "invalid"},
        {"errors": ""},
    ],
)
def test_contradictory_aggregate_counters_refuse(
    tmp_path: Path, attributes: dict[str, str]
) -> None:
    report = _report(tmp_path)
    doc = ET.parse(report)
    doc.getroot().attrib.update(attributes)
    doc.write(report, encoding="utf-8", xml_declaration=True)
    with pytest.raises(ValueError, match="aggregate"):
        require_exact_junit_tests(report, expected_tests=2)


@pytest.mark.parametrize(
    "attributes",
    [
        {},
        {"name": "pytest"},
        {"tests": "2"},
        {"tests": "2", "failures": "0", "errors": "0", "skipped": "0"},
    ],
)
def test_absent_or_consistent_aggregate_counters_accept(
    tmp_path: Path, attributes: dict[str, str]
) -> None:
    report = _report(tmp_path)
    doc = ET.parse(report)
    doc.getroot().attrib.update(attributes)
    doc.write(report, encoding="utf-8", xml_declaration=True)
    require_exact_junit_tests(report, expected_tests=2)
