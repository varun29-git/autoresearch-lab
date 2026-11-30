"""Safetensors header validation and bounded local or HTTP-range reads."""

import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union
from urllib.parse import quote

import numpy as np
import requests


MAX_HEADER_BYTES = 100 * 1024 * 1024
DTYPE_ITEM_SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}
_NUMPY_DTYPES = {
    "BOOL": np.dtype(np.bool_),
    "U8": np.dtype(np.uint8),
    "I8": np.dtype(np.int8),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "F16": np.dtype("<f2"),
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "F32": np.dtype("<f4"),
    "U64": np.dtype("<u8"),
    "I64": np.dtype("<i8"),
    "F64": np.dtype("<f8"),
}
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)$")


class SafetensorsError(ValueError):
    pass


def _validate_range(start: int, end: int, size: Optional[int] = None) -> None:
    if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
        raise SafetensorsError("byte-range bounds must be integers")
    if start < 0 or end < start:
        raise SafetensorsError(f"invalid byte range [{start}, {end})")
    if size is not None and end > size:
        raise SafetensorsError(f"byte range [{start}, {end}) exceeds file size {size}")


class LocalFileSource:
    def __init__(self, path: Union[str, os.PathLike], expected_size: Optional[int] = None):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        if expected_size is not None and self.size != expected_size:
            raise SafetensorsError(f"{self.path}: size {self.size} does not match expected {expected_size}")
        self.bytes_read = 0

    def read(self, start: int, end: int) -> bytes:
        _validate_range(start, end, self.size)
        with self.path.open("rb") as handle:
            handle.seek(start)
            data = handle.read(end - start)
        if len(data) != end - start:
            raise SafetensorsError(f"{self.path}: short read at [{start}, {end})")
        self.bytes_read += len(data)
        return data


class HTTPRangeSource:
    def __init__(
        self,
        url: str,
        expected_size: Optional[int] = None,
        session: Optional[requests.Session] = None,
        timeout: float = 60.0,
        attempts: int = 3,
    ):
        if attempts < 1:
            raise ValueError("attempts must be positive")
        self.url = url
        self.size = expected_size
        self.session = session or requests.Session()
        self.timeout = timeout
        self.attempts = attempts
        self.bytes_read = 0
        self.requested_ranges: List[Tuple[int, int]] = []

    def read(self, start: int, end: int) -> bytes:
        _validate_range(start, end, self.size)
        if start == end:
            return b""
        last_error = None
        for attempt in range(self.attempts):
            response = None
            try:
                response = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"},
                    stream=True,
                    timeout=self.timeout,
                )
                if response.status_code in {429, 500, 502, 503, 504} and attempt + 1 < self.attempts:
                    response.close()
                    continue
                if response.status_code != 206:
                    raise SafetensorsError(
                        f"range request failed or was ignored: HTTP {response.status_code} for {self.url}"
                    )
                match = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
                if not match:
                    raise SafetensorsError("missing or malformed Content-Range response header")
                actual_start, actual_end, total = (int(value) for value in match.groups())
                if (actual_start, actual_end) != (start, end - 1):
                    raise SafetensorsError(
                        f"server returned [{actual_start}, {actual_end + 1}) instead of [{start}, {end})"
                    )
                if self.size is not None and total != self.size:
                    raise SafetensorsError(f"remote size {total} does not match expected {self.size}")
                self.size = total
                chunks = []
                received = 0
                for chunk in response.iter_content(64 * 1024):
                    if not chunk:
                        continue
                    received += len(chunk)
                    if received > end - start:
                        raise SafetensorsError("server returned more bytes than requested")
                    chunks.append(chunk)
                if received != end - start:
                    raise SafetensorsError(f"short HTTP read: got {received} of {end - start} bytes")
                self.bytes_read += received
                self.requested_ranges.append((start, end))
                return b"".join(chunks)
            except requests.RequestException as exc:
                last_error = exc
                if attempt + 1 >= self.attempts:
                    break
            finally:
                if response is not None:
                    response.close()
        raise SafetensorsError(f"HTTP range request failed for {self.url}: {last_error}")


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    data_offsets: Tuple[int, int]
    file_offsets: Tuple[int, int]
    param_count: int
    storage_bytes: int

    @property
    def item_size(self) -> int:
        return DTYPE_ITEM_SIZES[self.dtype]


class SafetensorsFile:
    def __init__(self, source: Union[LocalFileSource, HTTPRangeSource], header_size: int, tensors: Mapping[str, TensorInfo], metadata: Mapping[str, str]):
        self.source = source
        self.header_size = header_size
        self.data_start = 8 + header_size
        self.tensors = dict(tensors)
        self.metadata = dict(metadata)
        self.file_size = source.size

    @classmethod
    def open(cls, source: Union[LocalFileSource, HTTPRangeSource]) -> "SafetensorsFile":
        if source.size is not None and source.size < 8:
            raise SafetensorsError("file is too short for a safetensors header")
        prefix = source.read(0, 8)
        if len(prefix) != 8:
            raise SafetensorsError("file is too short for a safetensors header")
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size > MAX_HEADER_BYTES:
            raise SafetensorsError(f"header size {header_size} exceeds safety limit {MAX_HEADER_BYTES}")
        if source.size is not None and 8 + header_size > source.size:
            raise SafetensorsError("header extends beyond end of file")
        raw_header = source.read(8, 8 + header_size)
        try:
            text = raw_header.decode("utf-8")
            header = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SafetensorsError(f"malformed safetensors JSON header: {exc}") from exc
        if not isinstance(header, dict):
            raise SafetensorsError("safetensors header must be a JSON object")
        tensors = {}
        for name, value in header.items():
            if name == "__metadata__":
                continue
            tensors[name] = _parse_tensor(name, value, 8 + header_size)
        _validate_payload(tensors.values(), source.size, 8 + header_size)
        metadata = header.get("__metadata__", {})
        if not isinstance(metadata, dict):
            raise SafetensorsError("__metadata__ must be a JSON object")
        return cls(source, header_size, tensors, metadata)

    def read_tensor_range(self, name: str, start: int = 0, end: Optional[int] = None) -> bytes:
        try:
            tensor = self.tensors[name]
        except KeyError as exc:
            raise KeyError(f"unknown tensor {name!r}") from exc
        if end is None:
            end = tensor.storage_bytes
        _validate_range(start, end, tensor.storage_bytes)
        absolute = tensor.file_offsets[0]
        return self.source.read(absolute + start, absolute + end)

    def read_tensor_bytes(self, name: str) -> bytes:
        return self.read_tensor_range(name)

    def read_tensor(self, name: str) -> np.ndarray:
        tensor = self.tensors[name]
        raw = self.read_tensor_bytes(name)
        if tensor.dtype == "BF16":
            bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            values = bits.view(np.float32)
        elif tensor.dtype in _NUMPY_DTYPES:
            values = np.frombuffer(raw, dtype=_NUMPY_DTYPES[tensor.dtype])
        else:
            raise SafetensorsError(f"NumPy conversion is unsupported for {tensor.dtype}; use read_tensor_bytes")
        return values.reshape(tensor.shape)


def _reject_duplicate_keys(pairs: Sequence[Tuple[str, object]]) -> Dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise SafetensorsError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_tensor(name: str, value: object, data_start: int) -> TensorInfo:
    if not name or not isinstance(value, dict):
        raise SafetensorsError(f"invalid tensor entry {name!r}")
    if set(value) != {"dtype", "shape", "data_offsets"}:
        raise SafetensorsError(f"{name}: expected exactly dtype, shape, and data_offsets")
    dtype = value["dtype"]
    shape_value = value["shape"]
    offsets = value["data_offsets"]
    if dtype not in DTYPE_ITEM_SIZES:
        raise SafetensorsError(f"{name}: unsupported dtype {dtype!r}")
    if not isinstance(shape_value, list) or any(not _is_int(dim) or dim < 0 for dim in shape_value):
        raise SafetensorsError(f"{name}: shape must contain non-negative integers")
    if not isinstance(offsets, list) or len(offsets) != 2 or any(not _is_int(offset) for offset in offsets):
        raise SafetensorsError(f"{name}: data_offsets must contain two integers")
    start, end = offsets
    if start < 0 or end < start:
        raise SafetensorsError(f"{name}: invalid data_offsets {offsets}")
    shape = tuple(shape_value)
    param_count = 1
    for dim in shape:
        param_count *= dim
    storage_bytes = param_count * DTYPE_ITEM_SIZES[dtype]
    if end - start != storage_bytes:
        raise SafetensorsError(
            f"{name}: payload length {end - start} does not match shape/dtype size {storage_bytes}"
        )
    return TensorInfo(name, dtype, shape, (start, end), (data_start + start, data_start + end), param_count, storage_bytes)


def _validate_payload(tensors: Sequence[TensorInfo], file_size: Optional[int], data_start: int) -> None:
    if file_size is None:
        raise SafetensorsError("file size is unknown")
    payload_size = file_size - data_start
    if payload_size < 0:
        raise SafetensorsError("negative payload size")
    cursor = 0
    for tensor in sorted(tensors, key=lambda item: (item.data_offsets[0], item.data_offsets[1], item.name)):
        start, end = tensor.data_offsets
        if start != cursor:
            kind = "overlap" if start < cursor else "gap"
            raise SafetensorsError(f"non-contiguous payload ({kind}) before {tensor.name}")
        if end > payload_size:
            raise SafetensorsError(f"{tensor.name}: data_offsets extend beyond end of file")
        cursor = end
    if cursor != payload_size:
        raise SafetensorsError(f"payload has {payload_size - cursor} unreferenced or trailing bytes")


def open_safetensors(
    source: Union[str, os.PathLike, LocalFileSource, HTTPRangeSource],
    expected_size: Optional[int] = None,
    session: Optional[requests.Session] = None,
    timeout: float = 60.0,
) -> SafetensorsFile:
    if isinstance(source, (LocalFileSource, HTTPRangeSource)):
        return SafetensorsFile.open(source)
    if isinstance(source, str) and source.startswith(("https://", "http://")):
        remote = HTTPRangeSource(source, expected_size=expected_size, session=session, timeout=timeout)
        return SafetensorsFile.open(remote)
    return SafetensorsFile.open(LocalFileSource(source, expected_size=expected_size))


def fetch_json(url: str, session: Optional[requests.Session] = None, timeout: float = 60.0) -> object:
    client = session or requests
    try:
        response = client.get(url, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, json.JSONDecodeError) as exc:
        raise SafetensorsError(f"failed to fetch JSON metadata from {url}: {exc}") from exc


def fetch_repo_tree(
    repo_id: str,
    revision: str,
    session: Optional[requests.Session] = None,
    timeout: float = 60.0,
) -> List[dict]:
    client = session or requests.Session()
    repo = quote(repo_id, safe="/")
    rev = quote(revision, safe="")
    url = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true&expand=true"
    entries = []
    while url:
        try:
            response = client.get(url, timeout=timeout)
            response.raise_for_status()
            page = response.json()
        except (requests.RequestException, json.JSONDecodeError) as exc:
            raise SafetensorsError(f"failed to fetch repository tree for {repo_id}@{revision}: {exc}") from exc
        if not isinstance(page, list):
            raise SafetensorsError("Hugging Face tree response must be a list")
        entries.extend(page)
        url = response.links.get("next", {}).get("url", "")
    paths = [entry.get("path") for entry in entries]
    if len(paths) != len(set(paths)):
        raise SafetensorsError("repository tree contains duplicate paths")
    return entries


def resolve_url(repo_id: str, revision: str, filename: str) -> str:
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{quote(filename, safe='/')}"
