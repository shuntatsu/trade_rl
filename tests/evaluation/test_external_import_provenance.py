"""Opt-in import-origin evidence must bind actually loaded regular modules."""

from __future__ import annotations

import importlib.machinery
import sys
from hashlib import sha256
from types import ModuleType

import pytest

from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.runs.external_imports import verify_loaded_package_imports
from trade_rl.evaluation.runs.external_provenance import (
    ExternalPackageInput,
    PackageFilePin,
    PackageSourcePin,
)


@pytest.fixture
def source(tmp_path, monkeypatch):
    package = "external_import_test"
    # A stale entry would bypass the actual import and its new source root.
    assert not any(
        name == package or name.startswith(package + ".") for name in sys.modules
    )
    root = tmp_path / package
    root.mkdir()
    files = {"__init__.py": b"VALUE = 1\n", "policy.py": b"VALUE = 2\n"}
    for name, raw in files.items():
        (root / name).write_bytes(raw)
    pin = PackageSourcePin(
        repository="example/research",
        commit="a" * 40,
        tree="b" * 40,
        package=package,
        wheel_sha256="c" * 64,
        wheel_size_bytes=1,
        files=tuple(
            PackageFilePin(name, len(raw), sha256(raw).hexdigest())
            for name, raw in sorted(files.items())
        ),
    )
    item = ExternalPackageInput(pin, tmp_path / "external.whl", root)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    import importlib

    try:
        importlib.import_module(package + ".policy")
        yield item
    finally:
        for name in tuple(sys.modules):
            if name == package or name.startswith(package + "."):
                sys.modules.pop(name, None)


def verify(source, **kwargs):
    return verify_loaded_package_imports(
        source,
        expected_pin_digest=content_digest(source.pin),
        required_modules=(source.pin.package, source.pin.package + ".policy"),
        **kwargs,
    )


def test_actual_imports_and_repeat_are_bound(source):
    result = verify(source)
    assert result.package_pin_digest == content_digest(source.pin)
    assert result.loaded_modules == (
        (source.pin.package, "__init__.py"),
        (source.pin.package + ".policy", "policy.py"),
    )
    assert verify(source, expected_observation_digest=result.digest) == result
    assert str(source.installed_package) not in repr(result)


@pytest.mark.parametrize(
    "kind",
    [
        "file",
        "spec",
        "loader",
        "path",
        "name",
        "missing",
        "extra",
        "bytes",
        "module_type",
    ],
)
def test_wrong_loaded_origin_or_bytes_refused(source, monkeypatch, kind):
    name = source.pin.package + ".policy"
    module = sys.modules[name]
    # Restore sys.modules before source teardown removes its imports.
    with monkeypatch.context() as patch:
        if kind == "file":
            patch.setattr(
                module, "__file__", str(source.installed_package / "__init__.py")
            )
        elif kind == "spec":
            patch.setattr(
                module.__spec__, "origin", str(source.installed_package / "__init__.py")
            )
        elif kind == "loader":
            patch.setattr(module.__spec__, "loader", object())
        elif kind == "path":
            patch.setattr(sys.modules[source.pin.package], "__path__", ["other"])
        elif kind == "name":
            patch.setattr(module, "__name__", "alias")
        elif kind == "missing":
            patch.delitem(sys.modules, name)
        elif kind == "extra":
            patch.setitem(
                sys.modules, source.pin.package + ".extra", ModuleType("extra")
            )
        elif kind == "bytes":
            (source.installed_package / "policy.py").write_bytes(b"VALUE = 9\n")
        else:
            patch.setitem(sys.modules, name, object())
        with pytest.raises(ValueError):
            verify(source)


def test_required_roster_and_expected_digest_refused(source):
    for roster in (
        (),
        ("foreign",),
        (source.pin.package + ".policy", source.pin.package),
        (source.pin.package, source.pin.package),
    ):
        with pytest.raises(ValueError):
            verify_loaded_package_imports(
                source,
                expected_pin_digest=content_digest(source.pin),
                required_modules=roster,
            )
    with pytest.raises(ValueError):
        verify_loaded_package_imports(
            source, expected_pin_digest="f" * 64, required_modules=(source.pin.package,)
        )
    with pytest.raises(ValueError):
        verify(source, expected_observation_digest="f" * 64)


def test_wrong_loader_path_is_not_accepted(source, monkeypatch):
    module = sys.modules[source.pin.package + ".policy"]
    loader = importlib.machinery.SourceFileLoader(
        module.__name__, str(source.installed_package / "__init__.py")
    )
    with monkeypatch.context() as patch:
        patch.setattr(module.__spec__, "loader", loader)
        patch.setattr(module, "__loader__", loader)
        with pytest.raises(ValueError):
            verify(source)


@pytest.mark.parametrize(
    ("owner", "attribute", "message"),
    [
        ("module", "__spec__", "loaded module is not a regular source import"),
        (
            "module",
            "__loader__",
            "loaded module origin differs from the pinned package",
        ),
        ("spec", "loader", "loaded module has incomplete import spec metadata"),
        ("spec", "name", "loaded module has incomplete import spec metadata"),
        ("spec", "origin", "loaded module has incomplete import spec metadata"),
        (
            "spec",
            "submodule_search_locations",
            "loaded module has incomplete import spec metadata",
        ),
        ("loader", "name", "loaded module has incomplete source loader metadata"),
        ("loader", "path", "loaded module has incomplete source loader metadata"),
    ],
)
@pytest.mark.parametrize("suffix", ["", ".policy"])
def test_incomplete_native_import_metadata_refused(
    source, monkeypatch, owner, attribute, message, suffix
):
    before = verify(source)
    module = sys.modules[source.pin.package + suffix]
    target = {
        "module": module,
        "spec": module.__spec__,
        "loader": module.__loader__,
    }[owner]
    with monkeypatch.context() as patch:
        patch.delattr(target, attribute)
        with pytest.raises(ValueError, match=f"^{message}$"):
            verify(source)
    assert verify(source, expected_observation_digest=before.digest) == before


@pytest.mark.parametrize("value", [None, ""])
@pytest.mark.parametrize("suffix", ["", ".policy"])
@pytest.mark.parametrize(
    ("owner", "attribute", "message"),
    [
        ("module", "__spec__", "loaded module is not a regular source import"),
        (
            "module",
            "__loader__",
            "loaded module origin differs from the pinned package",
        ),
        ("spec", "loader", "loaded module is not a regular source import"),
        ("spec", "name", "loaded module origin differs from the pinned package"),
        ("spec", "origin", "loaded module origin differs from the pinned package"),
        ("loader", "name", "loaded module origin differs from the pinned package"),
        ("loader", "path", "loaded module origin differs from the pinned package"),
    ],
)
def test_invalid_native_import_metadata_values_refused(
    source, monkeypatch, owner, attribute, message, suffix, value
):
    before = verify(source)
    module = sys.modules[source.pin.package + suffix]
    target = {
        "module": module,
        "spec": module.__spec__,
        "loader": module.__loader__,
    }[owner]
    with monkeypatch.context() as patch:
        patch.setattr(target, attribute, value)
        with pytest.raises(ValueError, match=f"^{message}$"):
            verify(source)
    assert verify(source, expected_observation_digest=before.digest) == before


@pytest.mark.parametrize("value", [None, "", [], ["foreign"], "mixed"])
@pytest.mark.parametrize("attribute", ["submodule_search_locations", "__path__"])
def test_invalid_package_search_locations_refused(
    source, monkeypatch, value, attribute
):
    before = verify(source)
    package = sys.modules[source.pin.package]
    if value == "mixed":
        value = [str(source.installed_package), "foreign"]
    target = package.__spec__ if attribute == "submodule_search_locations" else package
    with monkeypatch.context() as patch:
        patch.setattr(target, attribute, value)
        with pytest.raises(
            ValueError, match="^loaded package search path differs from its pin$"
        ):
            verify(source)
    assert verify(source, expected_observation_digest=before.digest) == before


@pytest.mark.parametrize("value", ["", [], ["foreign"], "pinned"])
def test_invalid_leaf_search_locations_refused(source, monkeypatch, value):
    before = verify(source)
    leaf = sys.modules[source.pin.package + ".policy"]
    if value == "pinned":
        value = [str(source.installed_package)]
    # None is required for a real non-package module, not a malformed value.
    assert leaf.__spec__.submodule_search_locations is None
    with monkeypatch.context() as patch:
        patch.setattr(leaf.__spec__, "submodule_search_locations", value)
        with pytest.raises(
            ValueError, match="^loaded non-package module has package search paths$"
        ):
            verify(source)
    assert verify(source, expected_observation_digest=before.digest) == before
