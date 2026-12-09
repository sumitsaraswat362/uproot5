# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
This module defines versioned models for ``TDatime``.
"""

from __future__ import annotations

__lazy_modules__ = {"awkward", "numpy"}

import struct
from typing import TYPE_CHECKING, Any, ClassVar

import awkward
import numpy

import uproot
import uproot.behaviors.TDatime

if TYPE_CHECKING:
    from collections.abc import Mapping, MutableMapping

    import uproot.reading
    import uproot.source.chunk
    import uproot.source.cursor

_tdatime_format1 = struct.Struct(">I")


class Model_TDatime(uproot.behaviors.TDatime.TDatime, uproot.model.Model):
    """
    A versionless :doc:`uproot.model.Model` for ``TDatime``.
    """

    def read_numbytes_version(
        self,
        chunk: uproot.source.chunk.Chunk,
        cursor: uproot.source.cursor.Cursor,
        context: MutableMapping[str, Any],
    ) -> None:
        pass

    def read_members(
        self,
        chunk: uproot.source.chunk.Chunk,
        cursor: uproot.source.cursor.Cursor,
        context: MutableMapping[str, Any],
        file: uproot.reading.ReadOnlyFile,
    ) -> None:
        forth_obj = uproot._awkwardforth.get_forth_obj(context)
        if forth_obj is not None:
            key = uproot._awkwardforth.get_first_key_number(context)
            forth_stash = uproot._awkwardforth.Node(
                f"node{key} TDatime :prebuilt",
                form_details={
                    "class": "RecordArray",
                    "contents": {
                        "fDatime": {
                            "class": "NumpyArray",
                            "primitive": "uint32",
                            "form_key": f"node{key}",
                        }
                    },
                    "parameters": {"__record__": "TDatime"},
                },
            )
            forth_stash.header_code.append(f"output node{key}-data int32\n")
            forth_stash.pre_code.append(f"stream !I-> node{key}-data\n")
            forth_obj.add_node(forth_stash)
            forth_obj.set_active_node(forth_stash)
        self._members["fDatime"] = cursor.field(chunk, _tdatime_format1, context)

    @classmethod
    def strided_interpretation(
        cls,
        file: uproot.reading.ReadOnlyFile,
        header: bool = False,
        tobject_header: bool = True,
        breadcrumbs: tuple[type[Any], ...] = (),
        original: Any = None,
    ) -> uproot.interpretation.objects.AsStridedObjects:
        members: list[tuple[Any, Any]] = [(None, None)]
        if header:
            members.append(("@num_bytes", numpy.dtype(">u4")))
            members.append(("@instance_version", numpy.dtype(">u2")))
        members.append(("fDatime", numpy.dtype(">u4")))
        return uproot.interpretation.objects.AsStridedObjects(
            cls, members, original=original
        )

    @classmethod
    def awkward_form(
        cls, file: uproot.reading.ReadOnlyFile, context: Mapping[str, Any]
    ) -> Any:
        contents = {}
        if context["header"]:
            contents["@num_bytes"] = uproot._util.awkward_form(
                numpy.dtype("u4"), file, context
            )
            contents["@instance_version"] = uproot._util.awkward_form(
                numpy.dtype("u2"), file, context
            )
        contents["fDatime"] = uproot._util.awkward_form(
            numpy.dtype(">u4"), file, context
        )
        return awkward.forms.RecordForm(
            list(contents.values()),
            list(contents.keys()),
            parameters={"__record__": "TDatime"},
        )

    base_names_versions: ClassVar[list[tuple[str, int]]] = []
    member_names: ClassVar[list[str]] = ["fDatime"]
    class_flags: ClassVar[dict[str, Any]] = {}
    class_code = None


uproot.classes["TDatime"] = Model_TDatime
