# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import inspect
import pathlib
import typing

import pytest

import uproot
import uproot._typing
import uproot.behaviors.RNTuple
import uproot.behaviors.TBranch
import uproot.behaviors.TH1
import uproot.behaviors.TH2Poly
import uproot.behaviors.TProfile
import uproot.behaviors.TTree
import uproot.model
import uproot.reading
import uproot.writing.writable


def test_py_typed_marker_present():
    pkg_dir = pathlib.Path(uproot.__file__).resolve().parent
    marker = pkg_dir / "py.typed"
    assert marker.is_file()


def test_public_all_exports_exist():
    assert hasattr(uproot, "__all__")
    for name in uproot.__all__:
        assert hasattr(uproot, name), f"uproot.__all__ entry {name!r} is missing"


def test_open_and_write_defaults():
    assert isinstance(uproot.open.defaults, dict)
    assert "handler" in uproot.open.defaults
    assert isinstance(uproot.create.defaults, dict)
    assert uproot.recreate.defaults is uproot.create.defaults
    assert uproot.update.defaults is uproot.create.defaults


def test_signatures_preserved_for_docstrings():
    sig_open = inspect.signature(uproot.open)
    assert "path" in sig_open.parameters
    assert "options" in sig_open.parameters

    sig_create = inspect.signature(uproot.create)
    assert "file_path" in sig_create.parameters
    assert "options" in sig_create.parameters

    sig_arrays = inspect.signature(uproot.behaviors.TBranch.HasBranches.arrays)
    assert "expressions" in sig_arrays.parameters
    assert "library" in sig_arrays.parameters


def test_graphed_signatures_annotated():
    graphed = pytest.importorskip("uproot._graphed")
    hints = typing.get_type_hints(graphed.graphed)
    assert "return" in hints


def test_mro_integrity():
    assert uproot.reading.CommonFileMethods in uproot.reading.ReadOnlyFile.__mro__
    assert (
        uproot.reading.CommonFileMethods in uproot.writing.writable.WritableFile.__mro__
    )
    assert uproot.behaviors.TBranch.HasBranches in uproot.behaviors.TTree.TTree.__mro__
    assert (
        uproot.behaviors.TBranch.HasBranches in uproot.behaviors.TBranch.TBranch.__mro__
    )
    assert uproot.behaviors.TH1.Histogram in uproot.behaviors.TProfile.TProfile.__mro__
    assert (
        uproot.behaviors.RNTuple.HasFields in uproot.behaviors.RNTuple.RNTuple.__mro__
    )
    assert uproot.model.Model in uproot.model.VersionedModel.__mro__


def test_runtime_type_hints_resolvable():
    assert hasattr(uproot._typing, "PathLike")
    assert hasattr(uproot.behaviors.TH2Poly, "TH2Poly")
    for obj in (
        uproot.reading.ReadOnlyDirectory,
        uproot.reading.ReadOnlyFile,
        uproot.writing.writable.WritableDirectory,
        uproot.writing.writable.WritableFile,
        uproot.writing.writable.WritableTree,
        uproot.writing.writable.WritableNTuple,
    ):
        assert isinstance(typing.get_type_hints(obj.__enter__), dict)
