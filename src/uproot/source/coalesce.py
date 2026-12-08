# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

"""Read coalescing algorithms

Inspired in part by https://github.com/cms-sw/cmssw/blob/master/IOPool/TFileAdaptor/src/ReadRepacker.h
"""

from __future__ import annotations

__lazy_modules__ = {
    "collections.abc",
    "concurrent.futures",
    "queue",
    "typing",
    "uproot._util",
    "uproot.exceptions",
    "uproot.source.chunk",
}

import queue
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

import uproot._util
import uproot.exceptions
import uproot.source.chunk


@dataclass
class CoalesceConfig:
    max_range_gap: int = 32 * 1024
    max_request_ranges: int = 1024
    max_request_bytes: int = 10 * 1024 * 1024
    min_first_request_bytes: int = 32 * 1024


DEFAULT_CONFIG = CoalesceConfig()


def _read_error(item: BaseException, description: str) -> OSError:
    message = f"failed to read {description}: {item!r}"
    # the nearest builtin OSError type lets callers catch the error by that type,
    # and OSError itself becomes a more specific type if its errno has one
    error_type = next(
        (
            cls
            for cls in type(item).__mro__
            if cls.__module__ == "builtins" and issubclass(cls, OSError)
        ),
        uproot.exceptions.CoalescedReadError,
    )
    error: OSError
    if isinstance(item, OSError) and item.errno is not None:
        error = error_type(item.errno, message, item.filename)
    else:
        error = error_type(message)
    # lets allow_read_errors_with_report match on the original error
    error_with_flag: Any = error
    error_with_flag.coalesced_read = True
    return error


class SliceFuture:
    def __init__(self, parent: Any, s: slice | int, description: str = "") -> None:
        self._parent = parent
        self._s = s
        self._description = description

    def add_done_callback(
        self, callback: Callable[[Any], Any], *, context: Any = None
    ) -> None:
        self._parent.add_done_callback(callback)

    def result(self, timeout: float | None = None) -> Any:
        if uproot._util.wasm:
            # Pyodide futures don't support timeout
            result = self._parent.result()
        else:
            result = self._parent.result(timeout=timeout)
        item = result[self._s]
        # fsspec's cat_ranges returns exceptions in place of data by default
        if isinstance(item, BaseException):
            raise _read_error(item, self._description) from item
        return item


@dataclass
class RangeRequest:
    start: int
    stop: int
    future: Any


@dataclass
class Cluster:
    ranges: list[RangeRequest]
    _stop: int | None = None

    @property
    def start(self) -> int:
        # since these are built from sorted ranges, this is the min start
        return self.ranges[0].start

    @property
    def stop(self) -> int:
        # Note: in order for this to work one has to use `append` for adding new ranges
        assert self._stop is not None
        return self._stop

    def append(self, range: RangeRequest) -> None:
        if self._stop is None or range.stop > self._stop:
            self._stop = range.stop
        self.ranges.append(range)

    def __len__(self) -> int:
        return self.stop - self.start

    def set_future(self, future: Any) -> None:
        for range in self.ranges:
            local_start = range.start - self.start
            local_stop = range.stop - self.start
            range.future = SliceFuture(future, slice(local_start, local_stop))


@dataclass
class CoalescedRequest:
    clusters: list[Cluster]

    def ranges(self) -> list[tuple[int, int]]:
        return [(cluster.start, cluster.stop) for cluster in self.clusters]

    def set_future(self, future: Future[Any] | Any, file_path: str) -> None:
        for i, cluster in enumerate(self.clusters):
            description = f"{file_path!r} bytes {cluster.start}:{cluster.stop}"
            cluster.set_future(SliceFuture(future, i, description))


def _merge_adjacent(
    ranges: list[RangeRequest], config: CoalesceConfig
) -> Iterator[Cluster]:
    sorted_ranges = sorted(ranges, key=lambda r: r.start)
    cluster = Cluster([])
    for current_range in sorted_ranges:
        if cluster.ranges and current_range.start - cluster.stop > config.max_range_gap:
            yield cluster
            cluster = Cluster([])
        cluster.append(current_range)
    if cluster.ranges:
        yield cluster


def _coalesce(
    ranges: list[RangeRequest], config: CoalesceConfig
) -> Iterator[CoalescedRequest]:
    clusters: list[Cluster] = []
    request_bytes: int = 0
    first_request = True
    for cluster in _merge_adjacent(ranges, config):
        if clusters and (
            len(clusters) >= config.max_request_ranges
            or request_bytes + len(cluster) >= config.max_request_bytes
            or (first_request and request_bytes >= config.min_first_request_bytes)
        ):
            yield CoalescedRequest(clusters)
            clusters = []
            request_bytes = 0
            first_request = False
        clusters.append(cluster)
        request_bytes += len(cluster)
    if clusters:
        yield CoalescedRequest(clusters)


def coalesce_requests(
    ranges: list[tuple[int, int]],
    submit_fn: Callable[[list[tuple[int, int]]], Any],
    source: uproot.source.chunk.Source,
    notifications: queue.Queue[uproot.source.chunk.Chunk],
    config: CoalesceConfig | None = None,
) -> list[uproot.source.chunk.Chunk]:
    if config is None:
        config = DEFAULT_CONFIG
    all_requests = [RangeRequest(start, stop, None) for start, stop in ranges]
    for merged_request in _coalesce(all_requests, config):
        future = submit_fn(merged_request.ranges())
        merged_request.set_future(future, source.file_path)

    def chunkify(req: RangeRequest) -> uproot.source.chunk.Chunk:
        chunk = uproot.source.chunk.Chunk(source, req.start, req.stop, req.future)
        if uproot._util.wasm:
            # Callbacks don't work in pyodide yet, so we call the notifier directly
            uproot.source.chunk.notifier(chunk, notifications)()
        else:
            req.future.add_done_callback(
                uproot.source.chunk.notifier(chunk, notifications)
            )
        return chunk

    return list(map(chunkify, all_requests))
