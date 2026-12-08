# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
Internal typing helpers, protocols, and type aliases for Uproot.

This module is not part of the public runtime API.
"""

from __future__ import annotations

__lazy_modules__ = {"collections.abc"}

from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, cast

if TYPE_CHECKING:
    import os

    import awkward as ak  # type: ignore[import-untyped]
    import boost_histogram as bh
    import dask.array as da
    import dask_awkward.lib.core as dak_core
    import fsspec  # type: ignore[import-untyped]
    import hist
    import numpy
    import numpy.typing as npt
    import pandas as pd

    import uproot.interpretation.library

PathLike: TypeAlias = "str | os.PathLike[str]"
FilterLike: TypeAlias = "str | Callable[[str], bool] | Iterable[Any] | None"
RenameLike: TypeAlias = (
    "str | Mapping[str, str] | Callable[[str], str] | Iterable[str] | None"
)
LibraryLike: TypeAlias = "str | uproot.interpretation.library.Library"

AwkwardArray: TypeAlias = "ak.Array"
AwkwardForm: TypeAlias = "ak.forms.Form"
BoostHistogram: TypeAlias = "bh.Histogram"
HistHistogram: TypeAlias = "hist.Hist[Any]"
DaskArray: TypeAlias = "da.Array"
DaskAwkwardArray: TypeAlias = "dak_core.Array"
FsspecAbstractFileSystem: TypeAlias = "fsspec.AbstractFileSystem"
NDArrayAny: TypeAlias = "npt.NDArray[Any]"
NumPyDType: TypeAlias = "numpy.dtype[Any]"
PandasDataFrame: TypeAlias = "pd.DataFrame"


class ReadableBinaryProtocol(Protocol):
    def read(self, size: int = ..., /) -> bytes: ...

    def seek(self, offset: int, whence: int = ..., /) -> int: ...


class WritableBinaryProtocol(Protocol):
    def read(self, size: int = ..., /) -> bytes: ...

    def write(self, data: Any, /) -> int: ...

    def seek(self, offset: int, whence: int = ..., /) -> int: ...

    def tell(self) -> int: ...

    def flush(self) -> None: ...


class ExecutorProtocol(Protocol):
    def submit(self, task: Callable[..., Any], *args: Any, **kwargs: Any) -> Any: ...


class SupportsWrite(Protocol):
    def write(self, data: str, /) -> Any: ...


class CallableWithDefaults(Protocol):
    __name__: str
    defaults: dict[str, Any]

    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


def attach_defaults(
    func: Callable[..., Any], defaults: dict[str, Any]
) -> CallableWithDefaults:
    typed_func = cast(CallableWithDefaults, func)
    typed_func.defaults = defaults
    return typed_func


__all__ = [
    "AwkwardArray",
    "AwkwardForm",
    "BoostHistogram",
    "CallableWithDefaults",
    "DaskArray",
    "DaskAwkwardArray",
    "ExecutorProtocol",
    "FilterLike",
    "FsspecAbstractFileSystem",
    "HistHistogram",
    "LibraryLike",
    "NDArrayAny",
    "NumPyDType",
    "PandasDataFrame",
    "PathLike",
    "ReadableBinaryProtocol",
    "RenameLike",
    "SupportsWrite",
    "WritableBinaryProtocol",
    "attach_defaults",
]
