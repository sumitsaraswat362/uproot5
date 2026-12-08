# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""
This module defines an interface to compression algorithms used by ROOT, as well
as functions for compressing and decompressing a :doc:`uproot.source.chunk.Chunk`.
"""

from __future__ import annotations

__lazy_modules__ = {"collections.abc", "cramjam", "numpy", "xxhash"}

import struct
from collections.abc import MutableMapping
from typing import TYPE_CHECKING, Any, Protocol, cast

import cramjam
import numpy
import xxhash

import uproot
import uproot.const

if TYPE_CHECKING:
    import numpy.typing as npt

    import uproot.source.chunk
    import uproot.source.cursor


class Compression:
    """
    Abstract class for objects that describe compression algorithms and levels.
    """

    _level: int

    if TYPE_CHECKING:
        name: str
        _2byte: bytes
        _method: bytes

        def compress(
            self, data: bytes | bytearray | memoryview | npt.NDArray[Any]
        ) -> bytes: ...

    def __init__(self, level: int) -> None:
        self.level = level  # type: ignore[misc]

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._level})"

    @classmethod
    def from_code(cls, code: int) -> Compression | None:
        """
        Constructs a :doc:`uproot.compression.Compression` from a raw
        ``fCompress`` integer.
        """
        return cls.from_code_pair(code // 100, code % 100)

    @classmethod
    def from_code_pair(cls, algorithm: int, level: int) -> Compression | None:
        """
        Constructs a :doc:`uproot.compression.Compression` from a pair of
        integers representing ``algorithm`` and ``level``.
        """
        if algorithm == 0 or level == 0:
            return None
        elif algorithm in algorithm_codes:
            return algorithm_codes[algorithm](level)
        else:
            raise ValueError(f"unrecognized compression algorithm code: {algorithm}")

    @property
    def code(self) -> int:
        """
        This :doc:`uproot.compression.Compression` as a raw ``fCompress``
        integer.
        """
        algorithm, level = self.code_pair
        return algorithm * 100 + level

    @property
    def code_pair(self) -> tuple[int, int]:
        """
        This :doc:`uproot.compression.Compression` as a 2-tuple of integers
        representing algorithm and level.
        """
        for const, cls in algorithm_codes.items():
            if type(self) is cls:
                return const, self._level
        else:
            raise ValueError(f"unrecognized compression type: {type(self)}")

    @property
    def level(self) -> int:
        """
        The compression level: 0 is uncompressed, 1 is minimally compressed, and
        higher levels increase compression. (See specific algorithms for maximum values.)
        """
        return self._level

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Compression):
            return self.name == other.name and self.level == other.level
        else:
            return False


class _DecompressZLIB:
    name: str = "ZLIB"
    _2byte: bytes = b"ZL"
    _method: bytes = b"\x08"
    library: str = "zlib"  # options: "zlib", "isal", "deflate"

    def decompress(
        self,
        data: bytes | bytearray | memoryview | npt.NDArray[Any],
        uncompressed_bytes: int | None = None,
    ) -> bytes:
        buf: Any = data
        if uncompressed_bytes is None:
            raise ValueError(
                "zlib decompression requires the number of uncompressed bytes"
            )
        if self.library == "zlib":
            import zlib

            return zlib.decompress(buf, bufsize=uncompressed_bytes)

        elif self.library == "isal":
            isal_zlib = uproot.extras.isal().isal_zlib
            return bytes(isal_zlib.decompress(buf, bufsize=uncompressed_bytes))

        elif self.library == "deflate":
            deflate = uproot.extras.deflate()
            return bytes(deflate.zlib_decompress(buf, uncompressed_bytes))

        else:
            raise ValueError(
                f"unrecognized ZLIB.library: {self.library!r}; must be one of ['zlib', 'isal', 'deflate']"
            )


class ZLIB(Compression, _DecompressZLIB):
    """
    Args:
        level (int, 0-9): Compression level: 0 is uncompressed, 1 is minimally
            compressed, and 9 is maximally compressed.

    Represents the ZLIB compression algorithm.

    If ``ZLIB.library`` is ``"zlib"`` (default), Uproot uses ``zlib`` from the
    Python standard library.

    If ``ZLIB.library`` is ``"isal"``, Uproot uses ``isal.isal_zlib``.

    If ``ZLIB.library`` is ``"deflate"``, Uproot uses ``deflate.deflate_zlib``.
    """

    def __init__(self, level: int) -> None:
        _DecompressZLIB.__init__(self)
        Compression.__init__(self, level)

    @property
    def level(self) -> int:
        """
        The compression level: 0 is uncompressed, 1 is minimally compressed, and
        9 is maximally compressed.

        This value to adapted to the ISAL compression levels if that library is used.
        Note: with ISAL 0 is lowest compression, not uncompressed!
              as such, we don't allow 0 in isal mode for compatibility reasons.
        """
        return self._level

    @level.setter
    def level(self, value: int) -> None:
        if not uproot._util.isint(value):
            raise TypeError("Compression level must be an integer")
        if not 0 <= value <= 9:
            raise ValueError("Compression level must be between 0 and 9 (inclusive)")
        self._level = int(value)

    def compress(
        self, data: bytes | bytearray | memoryview | npt.NDArray[Any]
    ) -> bytes:
        buf: Any = data
        if self.library == "zlib":
            import zlib

            return zlib.compress(buf, level=self._level)

        elif self.library == "isal":
            isal_zlib = uproot.extras.isal().isal_zlib
            if self._level == 0:
                raise ValueError(
                    'ZLIB.library="isal", and therefore requesting no compression '
                    "implicitly with level 0 is not allowed."
                )
            return bytes(isal_zlib.compress(buf, level=round(self._level / 3)))

        elif self.library == "deflate":
            deflate = uproot.extras.deflate()
            if self._level == 0:
                raise ValueError(
                    'ZLIB.library="deflate", and therefore requesting no compression '
                    "implicitly with level 0 is not allowed."
                )
            return bytes(deflate.zlib_compress(buf, round(self._level)))

        else:
            raise ValueError(
                f"unrecognized ZLIB.library: {self.library!r}; must be one of ['zlib', 'isal', 'deflate']"
            )


class _DecompressLZMA:
    name: str = "LZMA"
    _2byte: bytes = b"XZ"
    _method: bytes = b"\x00"

    def decompress(
        self,
        data: bytes | bytearray | memoryview | npt.NDArray[Any],
        uncompressed_bytes: int | None = None,
    ) -> bytes:
        buf: Any = data
        lzma: Any = getattr(cramjam, "xz", None) or getattr(
            getattr(cramjam, "experimental", None), "lzma", None
        )
        if lzma is None:
            import lzma as std_lzma

            return std_lzma.decompress(buf)
        if uncompressed_bytes is None:
            raise ValueError(
                "lzma decompression requires the number of uncompressed bytes"
            )
        return bytes(lzma.decompress(buf, output_len=uncompressed_bytes))


class LZMA(Compression, _DecompressLZMA):
    """
    Args:
        level (int, 0-9): Compression level: 0 is uncompressed, 1 is minimally
            compressed, and 9 is maximally compressed.

    Represents the LZMA compression algorithm.

    Uproot uses ``lzma`` from the ``cramjam`` package.
    """

    def __init__(self, level: int) -> None:
        _DecompressLZMA.__init__(self)
        Compression.__init__(self, level)

    @property
    def level(self) -> int:
        """
        The compression level: 0 is uncompressed, 1 is minimally compressed, and
        9 is maximally compressed.
        """
        return self._level

    @level.setter
    def level(self, value: int) -> None:
        if not uproot._util.isint(value):
            raise TypeError("Compression level must be an integer")
        if not 0 <= value <= 9:
            raise ValueError("Compression level must be between 0 and 9 (inclusive)")
        self._level = int(value)

    def compress(
        self, data: bytes | bytearray | memoryview | npt.NDArray[Any]
    ) -> bytes:
        buf: Any = data
        lzma: Any = getattr(cramjam, "xz", None) or getattr(
            getattr(cramjam, "experimental", None), "lzma", None
        )
        if lzma is None:
            import lzma as std_lzma

            return std_lzma.compress(buf, preset=self._level)
        return bytes(lzma.compress(buf, preset=self._level))


class _DecompressLZ4:
    name: str = "LZ4"
    _2byte: bytes = b"L4"
    _method: bytes = b"\x01"

    def decompress(
        self,
        data: bytes | bytearray | memoryview | npt.NDArray[Any],
        uncompressed_bytes: int | None = None,
    ) -> bytes:
        buf: Any = data
        lz4 = cramjam.lz4
        if uncompressed_bytes is None:
            raise ValueError(
                "lz4 block decompression requires the number of uncompressed bytes"
            )
        return bytes(lz4.decompress_block(buf, output_len=uncompressed_bytes))


class LZ4(Compression, _DecompressLZ4):
    """
    Args:
        level (int, 0-12): Compression level: 0 is uncompressed, 1 is minimally
            compressed, and 12 is maximally compressed. Currently, every level
            other than 0 compresses the same, with LZ4's fast compressor.

    Represents the LZ4 compression algorithm.

    The ``cramjam`` and ``xxhash`` libraries must be installed.
    """

    def __init__(self, level: int) -> None:
        _DecompressLZ4.__init__(self)
        Compression.__init__(self, level)

    @property
    def level(self) -> int:
        """
        The compression level: 0 is uncompressed, 1 is minimally compressed, and
        12 is maximally compressed.
        """
        return self._level

    @level.setter
    def level(self, value: int) -> None:
        if not uproot._util.isint(value):
            raise TypeError("Compression level must be an integer")
        if not 0 <= value <= 12:
            raise ValueError("Compression level must be between 0 and 12 (inclusive)")
        self._level = int(value)

    def compress(
        self, data: bytes | bytearray | memoryview | npt.NDArray[Any]
    ) -> bytes:
        buf: Any = data
        lz4 = cramjam.lz4
        return bytes(lz4.compress_block(buf, compression=self._level, store_size=False))


class _DecompressZSTD:
    name: str = "ZSTD"
    _2byte: bytes = b"ZS"
    _method: bytes = b"\x01"

    def decompress(
        self,
        data: bytes | bytearray | memoryview | npt.NDArray[Any],
        uncompressed_bytes: int | None = None,
    ) -> bytes:
        buf: Any = data
        zstd = cramjam.zstd
        if uncompressed_bytes is None:
            raise ValueError(
                "zstd block decompression requires the number of uncompressed bytes"
            )
        return bytes(zstd.decompress(buf, output_len=uncompressed_bytes))


class ZSTD(Compression, _DecompressZSTD):
    """
    Args:
        level (int, 0-11): ROOT compression level: 0 is uncompressed, 1 is
            minimally compressed, and 11 is maximally compressed. The level is
            stored as given (``ZSTD(5)`` is ROOT's ``505``) and, as in ROOT,
            doubled for Zstandard, so ``ZSTD(5)`` compresses at Zstandard level
            10 (see :ref:`uproot.compression.ZSTD.backend_level`).

    Represents the ZSTD compression algorithm.

    The ``cramjam`` library must be installed.
    """

    def __init__(self, level: int) -> None:
        _DecompressZSTD.__init__(self)
        Compression.__init__(self, level)
        self._compressor: Any = None

    @property
    def level(self) -> int:
        """
        The ROOT compression level: 0 is uncompressed, 1 is minimally
        compressed, and 11 is maximally compressed. It is doubled for Zstandard
        (see :ref:`uproot.compression.ZSTD.backend_level`).
        """
        return self._level

    @level.setter
    def level(self, value: int) -> None:
        if not uproot._util.isint(value):
            raise TypeError("Compression level must be an integer")
        if not 0 <= value <= 22:
            raise ValueError("Compression level must be between 0 and 22 (inclusive)")
        self._level = int(value)

    @property
    def backend_level(self) -> int:
        """
        The level handed to the ZSTD implementation.

        ROOT doubles the stored level and caps it at 22 (see ``ZipZSTD.cxx``),
        so a file written with ``505`` compresses at backend level 10.
        """
        return min(2 * self._level, 22)

    def compress(
        self, data: bytes | bytearray | memoryview | npt.NDArray[Any]
    ) -> bytes:
        buf: Any = data
        zstd = cramjam.zstd
        return bytes(zstd.compress(buf, level=self.backend_level))


algorithm_codes: dict[int, type[Compression]] = {
    uproot.const.kZLIB: ZLIB,
    uproot.const.kLZMA: LZMA,
    uproot.const.kLZ4: LZ4,
    uproot.const.kZSTD: ZSTD,
}

_decompress_ZLIB = _DecompressZLIB()
_decompress_LZMA = _DecompressLZMA()
_decompress_LZ4 = _DecompressLZ4()
_decompress_ZSTD = _DecompressZSTD()

_decompress_header_format = struct.Struct("2sBBBBBBB")
_decompress_checksum_format = struct.Struct(">Q")


class _DecompressCallable(Protocol):
    __name__: str
    hook_before_block: Any
    hook_after_block: Any

    def __call__(
        self,
        chunk: uproot.source.chunk.Chunk,
        cursor: uproot.source.cursor.Cursor,
        context: MutableMapping[str, Any],
        compressed_bytes: int,
        uncompressed_bytes: int,
        block_info: list[tuple[str, int, int]] | None = None,
    ) -> uproot.source.chunk.Chunk: ...


def _decompress(
    chunk: uproot.source.chunk.Chunk,
    cursor: uproot.source.cursor.Cursor,
    context: MutableMapping[str, Any],
    compressed_bytes: int,
    uncompressed_bytes: int,
    block_info: list[tuple[str, int, int]] | None = None,
) -> uproot.source.chunk.Chunk:
    """
    Args:
        chunk (:doc:`uproot.source.chunk.Chunk`): Buffer of contiguous data
            from the file :doc:`uproot.source.chunk.Source`.
        cursor (:doc:`uproot.source.cursor.Cursor`): Current position in
            that ``chunk``.
        context (dict): Auxiliary data used in deserialization.
        compressed_bytes (int): Number of compressed bytes to decompress.
        uncompressed_bytes (int): Number of uncompressed bytes to expect after
            decompression.
        block_info (None or empty list): List to fill with
            ``(compression type class, num compressed bytes, num uncompressed bytes)``
            observed in each compressed block.

    Decompresses ``compressed_bytes`` of a :doc:`uproot.source.chunk.Chunk`
    of data, starting at the ``cursor``.

    This function parses ROOT's 9-byte compression headers (17 bytes for LZ4
    because it includes a checksum), combining blocks if there are more than
    one, returning the result as a new :doc:`uproot.source.chunk.Chunk`.
    """
    assert compressed_bytes >= 0
    assert uncompressed_bytes >= 0

    start = cursor.copy()
    filled = 0
    num_blocks = 0

    decompressor: _DecompressZLIB | _DecompressLZMA | _DecompressLZ4 | _DecompressZSTD
    output: Any = None

    while cursor.displacement(start) < compressed_bytes:
        decompress.hook_before_block(
            chunk=chunk,
            cursor=cursor,
            context=context,
            compressed_bytes=compressed_bytes,
            uncompressed_bytes=uncompressed_bytes,
            start=start,
            filled=filled,
            num_blocks=num_blocks,
        )

        # https://github.com/root-project/root/blob/master/core/zip/src/RZip.cxx#L217
        # https://github.com/root-project/root/blob/master/core/lzma/src/ZipLZMA.c#L81
        # https://github.com/root-project/root/blob/master/core/lz4/src/ZipLZ4.cxx#L38
        algo, _method, c1, c2, c3, u1, u2, u3 = cursor.fields(
            chunk, _decompress_header_format, context
        )
        block_compressed_bytes = c1 + (c2 << 8) + (c3 << 16)
        block_uncompressed_bytes = u1 + (u2 << 8) + (u3 << 16)

        if algo == _decompress_ZLIB._2byte:
            decompressor = _decompress_ZLIB
            data = cursor.bytes(chunk, block_compressed_bytes, context)

        elif algo == _decompress_LZMA._2byte:
            decompressor = _decompress_LZMA
            data = cursor.bytes(chunk, block_compressed_bytes, context)

        elif algo == _decompress_LZ4._2byte:
            decompressor = _decompress_LZ4
            block_compressed_bytes -= 8
            expected_checksum = cursor.field(
                chunk, _decompress_checksum_format, context
            )
            data = cursor.bytes(chunk, block_compressed_bytes, context)

            lz4_data: Any = data
            computed_checksum = xxhash.xxh64(lz4_data).intdigest()
            if computed_checksum != expected_checksum:
                raise ValueError(
                    f"""computed checksum {computed_checksum} didn't match expected checksum {expected_checksum}
in file {chunk.source.file_path}"""
                )

        elif algo == _decompress_ZSTD._2byte:
            decompressor = _decompress_ZSTD
            data = cursor.bytes(chunk, block_compressed_bytes, context)

        elif algo == b"CS":
            raise ValueError(
                f"""unsupported compression algorithm: {algo} (according to """
                f"""ROOT comments, it hasn't been used in 20 years!
in file {chunk.source.file_path}"""
            )

        else:
            raise ValueError(f"""unrecognized compression algorithm: {algo}
in file {chunk.source.file_path}""")

        if block_info is not None:
            block_info.append(
                (decompressor.name, block_compressed_bytes, block_uncompressed_bytes)
            )

        uncompressed_bytestring = decompressor.decompress(
            data, block_uncompressed_bytes
        )

        if len(uncompressed_bytestring) != block_uncompressed_bytes:
            raise ValueError(
                f"""after successfully decompressing {num_blocks} blocks, a block of """
                f"""compressed size {block_compressed_bytes} decompressed to {len(uncompressed_bytestring)} bytes, but the """
                f"""block header expects {block_uncompressed_bytes} bytes.
in file {chunk.source.file_path}"""
            )

        uncompressed_array = numpy.frombuffer(
            uncompressed_bytestring, dtype=uproot.source.chunk.Chunk._dtype
        )

        if num_blocks == 0:
            if uncompressed_bytes == block_uncompressed_bytes:
                # the usual case: only one block
                output = uncompressed_array
                break

            else:
                output = numpy.empty(
                    uncompressed_bytes, dtype=uproot.source.chunk.Chunk._dtype
                )

        output[filled : filled + block_uncompressed_bytes] = uncompressed_array
        filled += block_uncompressed_bytes
        num_blocks += 1

        decompress.hook_after_block(
            chunk=chunk,
            cursor=cursor,
            context=context,
            compressed_bytes=compressed_bytes,
            uncompressed_bytes=uncompressed_bytes,
            start=start,
            filled=filled,
            num_blocks=num_blocks,
            output=output,
        )

    return uproot.source.chunk.Chunk.wrap(chunk.source, output)


def hook_before_block(**kwargs: Any) -> None:
    pass


def hook_after_block(**kwargs: Any) -> None:
    pass


decompress: _DecompressCallable = cast(_DecompressCallable, _decompress)
decompress.__name__ = "decompress"
decompress.hook_before_block = hook_before_block
decompress.hook_after_block = hook_after_block

_3BYTE_MAX = 2**24 - 1
_4byte = struct.Struct("<I")  # compressed sizes are 3-byte little endian!


def compress(
    data: bytes | bytearray | memoryview | npt.NDArray[Any],
    compression: Compression | None,
) -> bytes | bytearray | memoryview | npt.NDArray[Any]:
    """
    Args:
        data (bytes, memoryview, or NumPy array): Data to compress.
        compression (:doc:`uproot.compression.Compression`): Algorithm and level
            to use in compressing the data.

    Compress ``data`` using ``compression`` and return a bytes object (or the
    original object in some circumstances).

    This function generates ROOT's 9-byte compression headers (17 bytes for LZ4
    because it includes a checksum), with multiple blocks for each 2**24 - 1 bytes
    of input. The return value has all blocks concatenated into a single bytes
    object, and the splitting into multiple blocks is necessary because the compression
    headers can only specify uncompressed and compressed sizes up to 2**24 - 1.

    If the compression level (``compression.level``) is zero or the compressed
    output would be larger than the input, the input is returned instead, in whatever
    format (bytes, memoryview, or NumPy array) it was provided.
    """
    if compression is None or compression.level == 0:
        return data

    out: list[bytes] = []
    remaining: Any = data

    while len(remaining) > 0:
        block, remaining = remaining[:_3BYTE_MAX], remaining[_3BYTE_MAX:]

        compressed = compression.compress(block)
        len_compressed = len(compressed)

        if isinstance(compression, LZ4):
            computed_checksum = xxhash.xxh64(compressed).intdigest()
            checksum = _decompress_checksum_format.pack(computed_checksum)
            len_compressed += 8
        else:
            checksum = b""

        # An incompressible block can compress to *more* than the input (zlib
        # adds ~5 bytes/16 KiB, lz4 adds a header plus an 8-byte checksum). If
        # the compressed size doesn't fit in the 3-byte header field, the
        # high byte would be silently truncated, corrupting the block. ROOT
        # decides whether to compress on a whole-buffer basis, so we fall back
        # to storing ``data`` uncompressed (as the final guard below does) when
        # any block fails to shrink or would overflow the 3-byte size field.
        if len_compressed >= len(block) or len_compressed > _3BYTE_MAX:
            return data

        uncompressed_size = _4byte.pack(len(block))[:-1]
        compressed_size = _4byte.pack(len_compressed)[:-1]

        out.append(
            compression._2byte
            + compression._method
            + compressed_size
            + uncompressed_size
            + checksum
        )

        out.append(compressed)

    result = b"".join(out)

    if len(result) < len(data):
        return result
    else:
        return data
