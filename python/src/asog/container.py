"""The `.asog` container (format.md sections 1, 3.1 and 8).

A file is a 64-byte header, a UTF-8 JSON manifest and a payload. The payload holds the streams, each an
`count x channels` integer array stored as optional delta + zigzag coding, split into byte planes and
compressed with zlib, then the optional soundtrack. TRiGS runtime files (`.trigsbin`) use the same header
layout with the magic `TRIGSBIN`, so `read_manifest` reads both.

Version 2 (streaming) splits the splats into segments (format.md section 8): the manifest's `segments`
index lists each segment's clips, time range, byte range and streams; the top-level `streams` hold only
the tables every segment shares (the SH palette). `read` returns both versions in the same form, the
segments' rows concatenated in segment order.
"""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

MAGIC = b"ASOG"
HEADER_SIZE = 64
PAYLOAD_ALIGN = 64   # payloadOffset is a multiple of this
STREAM_ALIGN = 8     # the reference encoder starts every stream and the soundtrack on 8 bytes
VERSIONS = (1, 2)
SHARED_STREAMS = ("shpalette",)   # v2: rows are palette entries, not splats; one table for every segment


@dataclass(frozen=True)
class Header:
    manifest_offset: int
    manifest_length: int
    payload_offset: int
    payload_length: int


@dataclass
class Stream:
    """One encoded stream: its manifest entry (without byteOffset / byteLength) and its zlib bytes."""

    desc: dict
    data: bytes


def read_manifest(f: BinaryIO, magic: bytes = MAGIC) -> tuple[dict, Header]:
    """Read the header and the JSON manifest of an open file whose first bytes are `magic`."""
    f.seek(0)
    head = f.read(HEADER_SIZE)
    if len(head) < HEADER_SIZE or head[: len(magic)] != magic:
        raise ValueError(f"magic {head[:8]!r}, expected {magic!r}")
    header = Header(*struct.unpack("<QQQQ", head[16:48]))
    f.seek(header.manifest_offset)
    return json.loads(f.read(header.manifest_length)), header


def encode_stream(name: str, values: np.ndarray, *, delta: bool | None = None, level: int = 9) -> Stream:
    """Code an integer array `[count]` or `[count, channels]` as a stream.

    `delta=None` tries both with and without delta coding along the splat order and keeps the smaller.
    Zigzag coding is used exactly when the (delta-coded) values have a negative entry; the number of byte
    planes is the fewest that hold the largest coded value.
    """
    a = np.asarray(values).reshape(len(values), -1).astype(np.int64)
    best: Stream | None = None
    for use_delta in (False, True) if delta is None else (delta,):
        x = a.copy()
        if use_delta:
            x[1:] -= a[:-1]
        signed = bool(x.size and x.min() < 0)
        z = ((x << 1) ^ (x >> 63)).astype(np.uint64) if signed else x.astype(np.uint64)
        planes = max(1, (int(z.max(initial=0)).bit_length() + 7) // 8)
        # plane-major, then channel-major, then splat: raw[(p * channels + c) * count + i]
        raw = b"".join(((z >> np.uint64(8 * p)) & np.uint64(255)).astype(np.uint8).T.tobytes() for p in range(planes))
        data = zlib.compress(raw, level)
        if best is None or len(data) < len(best.data):
            desc = dict(name=name, count=a.shape[0], channels=a.shape[1], planes=planes, delta=use_delta, zigzag=signed)
            best = Stream(desc, data)
    assert best is not None
    return best


def decode_stream(desc: dict, data: bytes) -> np.ndarray:
    """Decode one stream's zlib bytes to an int64 array `[count, channels]`."""
    count, channels, planes = desc["count"], desc["channels"], desc["planes"]
    raw = zlib.decompress(data)
    if len(raw) != count * channels * planes:
        raise ValueError(f"stream {desc['name']}: inflated {len(raw)} bytes, expected {count * channels * planes}")
    bytes_ = np.frombuffer(raw, np.uint8).reshape(planes, channels, count).astype(np.uint64)
    z = np.zeros((channels, count), np.uint64)
    for p in range(planes):
        z |= bytes_[p] << np.uint64(8 * p)
    x = z.astype(np.int64)
    if desc["zigzag"]:
        x = (x >> 1) ^ -(x & 1)
    if desc["delta"]:
        x = np.cumsum(x, axis=1)
    return x.T


def _append(payload: bytearray, data: bytes) -> int:
    """Appends `data` to the payload on an 8-byte boundary; returns its offset."""
    payload += bytes(-len(payload) % STREAM_ALIGN)
    offset = len(payload)
    payload += data
    return offset


def _write_file(path: str | Path, manifest: dict, payload: bytes | bytearray) -> int:
    mj = json.dumps(manifest, separators=(",", ":")).encode()
    payload_offset = HEADER_SIZE + len(mj)
    payload_offset += -payload_offset % PAYLOAD_ALIGN
    head = MAGIC + bytes(12) + struct.pack("<QQQQ", HEADER_SIZE, len(mj), payload_offset, len(payload))
    head += bytes(HEADER_SIZE - len(head))
    with open(path, "wb") as f:
        f.write(head)
        f.write(mj)
        f.write(bytes(payload_offset - HEADER_SIZE - len(mj)))
        f.write(payload)
    return payload_offset + len(payload)


def write(path: str | Path, manifest: dict, streams: list[Stream], audio: tuple[bytes, str] | None = None) -> int:
    """Write an `.asog` v1 file: `manifest` gets its `streams` (and `audio`) entries filled in.

    `audio` is the sound file's bytes and its MIME type. Returns the file size in bytes.
    """
    payload = bytearray()
    entries = [dict(s.desc, byteOffset=_append(payload, s.data), byteLength=len(s.data)) for s in streams]
    manifest = dict(manifest)
    if audio is not None:
        sound, mime = audio
        manifest["audio"] = dict(mime=mime, byteOffset=_append(payload, sound), byteLength=len(sound))
    manifest["streams"] = entries
    return _write_file(path, manifest, payload)


def segment_plan(manifest: dict) -> list[list[int]]:
    """The clips of each v2 segment, in file order (format.md 8.1).

    The clips active over the whole timeline (a shared background) form the first segment; every other clip
    is a segment of its own, in the order of its active start.
    """
    duration = manifest["timeline"]["durationSeconds"]
    clips = manifest["clips"]
    always = [c for c, clip in enumerate(clips)
              if clip["global"]["activeTimeStart"] <= 0 and clip["global"]["activeTimeEnd"] >= duration]
    rest = sorted((c for c in range(len(clips)) if c not in always),
                  key=lambda c: (clips[c]["global"]["activeTimeStart"], c))
    return ([always] if always else []) + [[c] for c in rest]


def segment_rows(manifest: dict, flags: np.ndarray) -> list[np.ndarray]:
    """Per segment of `segment_plan`, the rows (splats, in their order) of the clips it holds."""
    clip = np.asarray(flags).reshape(-1) >> 1
    seg_of_clip = np.full(len(manifest["clips"]), -1)
    for k, clips in enumerate(segment_plan(manifest)):
        seg_of_clip[clips] = k
    if clip.size and (clip.max() >= len(seg_of_clip)):
        raise ValueError("splats of a clip that is not in the manifest")
    seg = seg_of_clip[clip]
    return [np.nonzero(seg == k)[0] for k in range(int(seg_of_clip.max()) + 1)]


def write_v2(path: str | Path, manifest: dict, arrays: dict[str, np.ndarray], audio: tuple[bytes, str] | None = None,
             *, level: int = 9, deltas: dict[str, bool | None] | None = None) -> int:
    """Write an `.asog` v2 (streaming) file from the integer arrays of every stream (as `read` returns them).

    The splats are split into the segments of `segment_plan`, each keeping the rows' order, and every
    per-splat stream is coded again per segment. Payload order: the shared streams, the soundtrack, then the
    segments (format.md 8.2). `deltas`: a fixed delta choice per stream name (default: the smaller of both).
    Returns the file size in bytes.
    """
    deltas = deltas or {}
    plan = segment_plan(manifest)
    rows_of = segment_rows(manifest, arrays["flags"])
    payload = bytearray()
    shared = []
    for name in SHARED_STREAMS:
        if name in arrays:
            st = encode_stream(name, arrays[name], delta=deltas.get(name), level=level)
            shared.append(dict(st.desc, byteOffset=_append(payload, st.data), byteLength=len(st.data)))
    manifest = {k: v for k, v in manifest.items() if k not in ("streams", "audio", "segments")}
    manifest["version"] = 2
    if audio is not None:
        sound, mime = audio
        manifest["audio"] = dict(mime=mime, byteOffset=_append(payload, sound), byteLength=len(sound))
    segments = []
    for clips, rows in zip(plan, rows_of):
        payload += bytes(-len(payload) % STREAM_ALIGN)
        start = len(payload)
        entries = []
        for name, values in arrays.items():
            if name in SHARED_STREAMS:
                continue
            st = encode_stream(name, values[rows], delta=deltas.get(name), level=level)
            entries.append(dict(st.desc, byteOffset=_append(payload, st.data), byteLength=len(st.data)))
        g = [manifest["clips"][c]["global"] for c in clips]
        segments.append(dict(clips=clips, count=len(rows), timeStart=min(x["activeTimeStart"] for x in g),
                             timeEnd=max(x["activeTimeEnd"] for x in g), byteOffset=start,
                             byteLength=len(payload) - start, streams=entries))
    manifest["streams"] = shared
    manifest["segments"] = segments
    return _write_file(path, manifest, payload)


def stream_entries(manifest: dict) -> list[dict]:
    """Every stream entry of a v1 or v2 manifest (v2: the shared ones, then each segment's)."""
    return manifest["streams"] + [s for seg in manifest.get("segments", []) for s in seg["streams"]]


def check_version(manifest: dict, path: str | Path = "") -> None:
    if manifest.get("format") != "asog" or manifest.get("version") not in VERSIONS:
        raise ValueError(f"{path}: manifest format {manifest.get('format')!r} v{manifest.get('version')}, "
                         f"expected asog v1 or v2")


def read(path: str | Path) -> tuple[dict, dict[str, np.ndarray], bytes | None]:
    """Read an `.asog` file: manifest, every stream decoded (name -> `[count, channels]` int64), soundtrack bytes.

    For v2 the per-splat streams are the segments' rows concatenated in segment order.
    """
    with open(path, "rb") as f:
        manifest, header = read_manifest(f)
        check_version(manifest, path)

        def load(desc: dict) -> np.ndarray:
            f.seek(header.payload_offset + desc["byteOffset"])
            return decode_stream(desc, f.read(desc["byteLength"]))

        streams = {desc["name"]: load(desc) for desc in manifest["streams"]}
        parts: dict[str, list[np.ndarray]] = {}
        for seg in manifest.get("segments", []):
            for desc in seg["streams"]:
                parts.setdefault(desc["name"], []).append(load(desc))
        streams.update({name: np.concatenate(p) for name, p in parts.items()})
        audio = None
        if "audio" in manifest:
            f.seek(header.payload_offset + manifest["audio"]["byteOffset"])
            audio = f.read(manifest["audio"]["byteLength"])
    return manifest, streams, audio


def to_v2(src: str | Path, dst: str | Path, *, level: int = 9) -> int:
    """Rewrite a v1 file as v2 (streaming) without decoding to floats: the same integers, split into segments.

    Every splat keeps its quantised values and the shared quantisation tables stay as they are, so the v2
    file decodes to exactly the v1 file's splats, reordered segment by segment. Returns the file size.
    """
    manifest, streams, audio = read(src)
    if manifest["version"] != 1:
        raise ValueError(f"{src}: already v{manifest['version']}")
    deltas = {s["name"]: s["delta"] for s in manifest["streams"]}
    sound = (audio, manifest["audio"]["mime"]) if audio is not None else None
    return write_v2(dst, manifest, streams, sound, level=level, deltas=deltas)
