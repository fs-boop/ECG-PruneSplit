#!/usr/bin/env python3
"""Deterministic byte-exact ECF2 application frame copied from frozen EXP02."""
from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass
from typing import Iterable

import numpy as np

MAGIC = b"ECF2"
FRAME_VERSION = 1
CODEC_ID_ZLIB = 1
CODEC_LEVEL = 6
FRAME_NAME = "ECF2_v1_zlib_level6"
_FRAME = struct.Struct("<4sBBBBH")
_TENSOR = struct.Struct("<BBBBQQI")
_DTYPE_TO_CODE = {np.dtype("<f4"): 1}
_CODE_TO_DTYPE = {1: np.dtype("<f4")}


@dataclass(frozen=True)
class FrameStats:
    raw_feature_bytes: int
    compressed_payload_bytes: int
    metadata_bytes: int
    application_frame_bytes: int
    tensor_count: int
    raw_sha256: str


def _array(value: object) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.dtype != np.dtype("float32"):
        raise TypeError("ECF2 v1 requires float32 tensors, got %s" % array.dtype)
    if array.ndim < 1 or array.ndim > 8 or any(int(x) < 1 for x in array.shape):
        raise ValueError("tensor dimensions must be nonempty and ndim must be 1..8")
    return np.ascontiguousarray(array.astype("<f4", copy=False))


def encode_frame(cut_index: int, tensors: Iterable[object]):
    if not isinstance(cut_index, int) or isinstance(cut_index, bool) or not 0 <= cut_index <= 255:
        raise ValueError("cut_index must be an integer in [0,255]")
    arrays = [_array(x) for x in tensors]
    if not arrays or len(arrays) > 65535:
        raise ValueError("tensor_count must be in [1,65535]")
    records = []
    digest = hashlib.sha256()
    for array in arrays:
        raw = array.tobytes(order="C")
        digest.update(raw)
        payload = zlib.compress(raw, CODEC_LEVEL)
        records.append(
            (raw, payload, tuple(int(x) for x in array.shape), zlib.crc32(raw) & 0xFFFFFFFF)
        )
    frame = bytearray(
        _FRAME.pack(MAGIC, FRAME_VERSION, CODEC_ID_ZLIB, CODEC_LEVEL, cut_index, len(records))
    )
    for raw, payload, shape, crc in records:
        frame.extend(
            _TENSOR.pack(
                _DTYPE_TO_CODE[np.dtype("<f4")], 1, len(shape), 1, len(raw), len(payload), crc
            )
        )
        frame.extend(struct.pack("<" + "I" * len(shape), *shape))
        frame.extend(payload)
    compressed = sum(len(x[1]) for x in records)
    raw_bytes = sum(len(x[0]) for x in records)
    metadata = len(frame) - compressed
    return bytes(frame), FrameStats(
        raw_bytes, compressed, metadata, len(frame), len(records), digest.hexdigest()
    )


def decode_frame(frame: bytes, expected_cut_index=None):
    view = memoryview(frame)
    if len(view) < _FRAME.size:
        raise ValueError("truncated ECF2 frame header")
    magic, version, codec_id, level, cut_index, count = _FRAME.unpack_from(view, 0)
    if (magic, version, codec_id, level) != (MAGIC, FRAME_VERSION, CODEC_ID_ZLIB, CODEC_LEVEL):
        raise ValueError("unsupported ECF2 protocol")
    if expected_cut_index is not None and cut_index != expected_cut_index:
        raise ValueError("cut_index mismatch")
    if count < 1:
        raise ValueError("empty ECF2 frame")
    offset = _FRAME.size
    arrays = []
    compressed_total = raw_total = 0
    digest = hashlib.sha256()
    for _ in range(count):
        if offset + _TENSOR.size > len(view):
            raise ValueError("truncated ECF2 tensor header")
        dtype_code, byteorder_code, ndim, flags, raw_len, comp_len, crc = _TENSOR.unpack_from(
            view, offset
        )
        offset += _TENSOR.size
        if (
            dtype_code not in _CODE_TO_DTYPE
            or byteorder_code != 1
            or not 1 <= ndim <= 8
            or flags != 1
        ):
            raise ValueError("unsupported ECF2 tensor metadata")
        dims_size = 4 * ndim
        if offset + dims_size > len(view):
            raise ValueError("truncated ECF2 tensor shape")
        shape = struct.unpack_from("<" + "I" * ndim, view, offset)
        offset += dims_size
        if (
            any(x < 1 for x in shape)
            or int(np.prod(shape, dtype=np.int64)) * _CODE_TO_DTYPE[dtype_code].itemsize != raw_len
        ):
            raise ValueError("invalid ECF2 tensor shape/length")
        if offset + comp_len > len(view):
            raise ValueError("truncated ECF2 compressed payload")
        try:
            raw = zlib.decompress(view[offset : offset + comp_len])
        except zlib.error as error:
            raise ValueError("invalid ECF2 compressed payload") from error
        offset += comp_len
        if len(raw) != raw_len or (zlib.crc32(raw) & 0xFFFFFFFF) != crc:
            raise ValueError("ECF2 raw length or CRC mismatch")
        digest.update(raw)
        arrays.append(np.frombuffer(raw, dtype=_CODE_TO_DTYPE[dtype_code]).reshape(shape).copy())
        compressed_total += int(comp_len)
        raw_total += int(raw_len)
    if offset != len(view):
        raise ValueError("trailing bytes after ECF2 frame")
    return arrays, {
        "cut_index": int(cut_index),
        "tensor_count": int(count),
        "raw_feature_bytes": raw_total,
        "compressed_payload_bytes": compressed_total,
        "metadata_bytes": len(frame) - compressed_total,
        "application_frame_bytes": len(frame),
        "raw_sha256": digest.hexdigest(),
        "frame_version": FRAME_NAME,
    }
