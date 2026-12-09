# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
This module provides an interface between Uproot and PyROOT.

PyROOT is a *complete* set of ROOT bindings generated automatically from ROOT's
reflected C++ code. Uproot is a pure Python reimplementation of ROOT I/O, with
incomplete coverage of ROOT's suite of classes, but without an install-time
dependence on ROOT.

The only point of contact between Uproot and PyROOT is that they both recognize
the same *serialized* form of ROOT objects, so conversions in this module proceed
by serializing and deserializing the objects through a TMessage. This makes it
possible to

- convert any PyROOT object into its Uproot :doc:`uproot.model.Model` *if Uproot can read it* (which is possible for most classes)
- convert any Uproot :doc:`uproot.model.Model` into the corresponding PyROOT object *if Uproot can write it* (which is considerably more constrained; mostly just histograms).

This module also makes it possible for PyROOT objects to be added to ROOT files
that Uproot is writing (regardless of whether Uproot could read such objects).
"""

from __future__ import annotations

__lazy_modules__ = {"numpy", "uuid"}

import threading
import uuid
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast

import numpy

import uproot

if TYPE_CHECKING:
    from uproot._typing import NDArrayAny


class _ToPyROOTCallable(Protocol):
    __name__: str
    __qualname__: str
    _Uproot_FromTMessage: Any

    def __call__(self, obj: uproot.model.Model, name: str | None = None) -> Any: ...


def _to_pyroot(obj: uproot.model.Model, name: str | None = None) -> Any:
    """
    Args:
        obj (:doc:`uproot.model.Model`): The Uproot model to convert.
        name (str or None): A name for the new PyROOT object.

    Converts an :doc:`uproot.model.Model` into a PyROOT object *if it is writable by Uproot*.
    A minority of Uproot models are writable, mostly just histograms. Writability
    is necessary for conversion to PyROOT because it is serialized through a
    ROOT TMessage.
    """
    import ROOT

    if to_pyroot._Uproot_FromTMessage is None:
        ROOT.gInterpreter.Declare("""
class _Uproot_FromTMessage : public TMessage {
public:
    _Uproot_FromTMessage(void* buffer, Int_t size): TMessage(buffer, size) { }
};
""")
        to_pyroot._Uproot_FromTMessage = ROOT._Uproot_FromTMessage

    serialized = uproot.serialization.serialize_object_any(obj, name)
    buffer = numpy.empty(len(serialized) + 8, numpy.uint8)
    buffer[:8].view(numpy.uint64)[0] = ROOT.kMESS_OBJECT
    buffer[8:] = numpy.frombuffer(serialized, numpy.uint8)

    message = to_pyroot._Uproot_FromTMessage(buffer, len(buffer))
    out = message.ReadObject(message.GetClass())
    message.DetachBuffer()
    return out


to_pyroot: _ToPyROOTCallable = cast(_ToPyROOTCallable, _to_pyroot)
to_pyroot.__name__ = "to_pyroot"
to_pyroot.__qualname__ = "to_pyroot"
to_pyroot._Uproot_FromTMessage = None


class _PyROOTToBufferCallable(Protocol):
    __name__: str
    __qualname__: str
    _lock: threading.Lock
    _copy: Any

    def __call__(self, obj: Any) -> NDArrayAny: ...


def _pyroot_to_buffer(obj: Any) -> NDArrayAny:
    """
    Args:
        obj (PyROOT object inheriting from TObject): PyROOT object to serialize.

    Serializes a PyROOT object into a NumPy array.
    """
    import ROOT

    with pyroot_to_buffer._lock:
        if pyroot_to_buffer._copy is None:
            ROOT.gInterpreter.Declare("""
void _uproot_copy_tmessage(TMessage& message, size_t out_addr) {
    memcpy((void*)out_addr, message.Buffer() + 8, message.Length() - 8);
}
""")
            pyroot_to_buffer._copy = ROOT._uproot_copy_tmessage

        message = ROOT.TMessage(ROOT.kMESS_OBJECT)
        message.SetCompressionLevel(0)
        message.WriteObject(obj)
        # TMessage prepends an 8-byte header (4-byte length + 4-byte kMESS_OBJECT
        # type tag) before the serialized object data; skip it in both the copy
        # offset and the output length.
        length = message.Length() - 8
        buffer = numpy.empty(length, numpy.uint8)
        pyroot_to_buffer._copy(message, buffer.ctypes.data)
        return buffer


pyroot_to_buffer: _PyROOTToBufferCallable = cast(
    _PyROOTToBufferCallable, _pyroot_to_buffer
)
pyroot_to_buffer.__name__ = "pyroot_to_buffer"
pyroot_to_buffer.__qualname__ = "pyroot_to_buffer"
pyroot_to_buffer._lock = threading.Lock()
pyroot_to_buffer._copy = None


class _GetStreamersOnce:
    _custom_classes: ClassVar[dict[str, Any]] = {}
    _streamers: ClassVar[dict[str, dict[int, Any]]] = {}
    _streamer_dependencies: ClassVar[dict[tuple[str, int], list[Any]]] = {}
    _memfile_copy: Any = None

    def __init__(self, obj: Any) -> None:
        self._obj = obj

    def class_named(
        self, classname: str, version: int | str | None = None
    ) -> type[Any]:
        return uproot.reading.ReadOnlyFile.class_named(
            cast("uproot.reading.ReadOnlyFile", self), classname, version
        )

    def streamers_named(self, classname: str) -> list[Any]:
        return uproot.reading.ReadOnlyFile.streamers_named(
            cast("uproot.reading.ReadOnlyFile", self), classname
        )

    def streamer_named(self, classname: str, version: int | str = "max") -> Any:
        return uproot.reading.ReadOnlyFile.streamer_named(
            cast("uproot.reading.ReadOnlyFile", self), classname, version=version
        )

    @property
    def custom_classes(self) -> dict[str, Any]:
        return self._custom_classes

    @property
    def file_path(self) -> None:
        return None

    class ArrayFile:
        def __init__(self, array: NDArrayAny) -> None:
            self.array = array
            self.current = 0

        def seek(self, position: int) -> None:
            self.current = position

        def read(self, num_bytes: int) -> NDArrayAny:
            position = self.current + num_bytes
            out = self.array[self.current : position]
            self.current = position
            return out

    @property
    def streamers(self) -> dict[str, dict[int, Any]]:
        tclass = self._obj.IsA()
        obj_classname = tclass.GetName()
        obj_version = tclass.GetClassVersion()
        if self._streamers.get(obj_classname, {}).get(obj_version, None) is None:
            import ROOT

            if _GetStreamersOnce._memfile_copy is None:
                ROOT.gInterpreter.Declare("""
Long64_t _uproot_memfile_copyto(TMemFile& mf, size_t out_addr, Long64_t maxsize) {
    return mf.CopyTo((void*)out_addr, maxsize);
}
""")
                _GetStreamersOnce._memfile_copy = ROOT._uproot_memfile_copyto

            memfile = ROOT.TMemFile("noname.root", "new")
            memfile.SetCompressionLevel(0)
            memfile.WriteObjectAny(self._obj, self._obj.IsA(), "noname")
            memfile.WriteStreamerInfo()
            memfile.Close()

            buffer = numpy.empty(memfile.GetEND(), numpy.uint8)
            _GetStreamersOnce._memfile_copy(memfile, buffer.ctypes.data, len(buffer))

            with uproot.reading.open(_GetStreamersOnce.ArrayFile(buffer)) as file:
                dependencies = self._streamer_dependencies[
                    obj_classname, obj_version
                ] = []

                for classname, versions in file.file.streamers.items():
                    if classname not in self._streamers:
                        self._streamers[classname] = {}
                    for version, streamerinfo in versions.items():
                        self._streamers[classname][version] = streamerinfo
                        dependencies.append(streamerinfo)

        return self._streamers


class _NoFile:
    def __init__(self) -> None:
        import ROOT

        self._file_path = ""
        self._options: dict[str, Any] = {}
        self._fVersion: int = ROOT.gROOT.GetVersionInt()
        self._fBEGIN = 0
        self._fEND = 0
        self._fSeekFree = 0
        self._fNbytesFree = 0
        self._nfree = 0
        self._fNbytesName = 0
        self._fUnits = 0
        self._fCompress = 0
        self._fSeekInfo = 0
        self._fNbytesInfo = 0
        self._fUUID_version = 1
        self._fUUID = uuid.UUID("00000000-0000-0000-0000-000000000000")

    @property
    def streamers(self) -> dict[str, dict[int, Any]]:
        return _GetStreamersOnce._streamers

    @property
    def custom_classes(self) -> dict[str, Any]:
        return _GetStreamersOnce._custom_classes


def from_pyroot(obj: Any) -> Any:
    """
    Args:
        obj (PyROOT object inheriting from TObject): PyROOT object to convert to
            an Uproot :doc:`uproot.model.Model`.

    Converts a PyROOT object into its corresponding Uproot :doc:`uproot.model.Model`
    *if it is readable by Uproot*. Most ROOT classes are readable by Uproot. Readability
    is necessary for conversion from PyROOT because the object is serialized through a
    ROOT TMessage.
    """
    buffer = pyroot_to_buffer(obj)
    chunk = uproot.source.chunk.Chunk.wrap(
        cast("uproot.source.chunk.Source", None), buffer
    )
    cursor = uproot.source.cursor.Cursor(0)
    maybestreamers = _GetStreamersOnce(obj)
    detatched = _NoFile()
    return uproot.deserialization.read_object_any(
        chunk,
        cursor,
        {},
        cast("uproot.reading.ReadOnlyFile", maybestreamers),
        cast("uproot.reading.CommonFileMethods", detatched),
        None,
    )


class _PyROOTWritable:
    def __init__(self, obj: Any) -> None:
        self._obj = obj

    @property
    def class_rawstreamers(self) -> list[Any]:
        tclass = self._obj.IsA()
        key = (tclass.GetName(), tclass.GetClassVersion())
        return _GetStreamersOnce._streamer_dependencies.get(key, [])

    @property
    def classname(self) -> str:
        tclass = self._obj.IsA()
        return str(tclass.GetName())

    @property
    def fTitle(self) -> str:
        return str(self._obj.GetTitle())

    def serialize(self, name: str | None = None) -> bytes:
        if name is None or name == self._obj.GetName():
            obj = self._obj
        else:
            obj = self._obj.Clone(name)

        return bytes(pyroot_to_buffer(obj)[len(self.classname) + 9 :].tobytes())
