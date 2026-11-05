"""Read the VAST 2020 MC1 zip and convert CGCS-GraphData.csv to column files.

Supplied data facts (from inspecting the archive, not from documentation):

- The archive has no central directory, so `zipfile` and `unzip` reject it.
  Entries are found by walking local file headers from the start.
- The first entry, CGCS-GraphData.csv, is deflate-compressed with a zip64
  extra field in its local header giving the real sizes (the 32-bit size
  fields hold 0xFFFFFFFF). Its general-purpose flag is 0, so no data
  descriptor follows it. Other entries may carry a data descriptor (flag
  bit 3), in which case the sizes are only known after inflating.
- Columns: Source,eType,Target,Time,Weight,SourceLocation,TargetLocation,
  SourceLatitude,SourceLongitude,TargetLatitude,TargetLongitude.
  About 124 million rows. The lat/lon columns are dropped here.
- Every other entry in the archive is a VAST 2019 file mispackaged
  upstream; they are listed in meta.json and skipped.

Everything is streamed: memory use is bounded by the block size, not the
archive size.
"""

from __future__ import annotations

import io
import json
import struct
import zlib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

LOCAL_SIG = b"PK\x03\x04"
DESC_SIG = b"PK\x07\x08"
CENTRAL_SIG = b"PK\x01\x02"
ZIP64_EXTRA_ID = 0x0001

SOURCE_URL = (
    "https://visualdata.wustl.edu/varepository/VAST_Challenge_2020/"
    "challenges/Mini-Challenge_1/dataset/MC1.zip"
)
GRAPH_ENTRY = "CGCS-GraphData.csv"
ALL_COLUMNS = [
    "Source", "eType", "Target", "Time", "Weight", "SourceLocation", "TargetLocation",
    "SourceLatitude", "SourceLongitude", "TargetLatitude", "TargetLongitude",
]
# Columns kept and their on-disk dtypes. Locations use int16 with -1 for missing.
KEEP_DTYPES: dict[str, np.dtype] = {
    "Source": np.dtype("int32"),
    "eType": np.dtype("int8"),
    "Target": np.dtype("int32"),
    "Time": np.dtype("int64"),
    "Weight": np.dtype("float32"),
    "SourceLocation": np.dtype("int16"),
    "TargetLocation": np.dtype("int16"),
}
REQUIRED = ["Source", "eType", "Target", "Time"]


class _InflateStream(io.RawIOBase):
    """Inflate one deflate entry from a file object, chunk by chunk.

    If `compressed_size` is known the stream reads exactly that many bytes.
    Otherwise it feeds data until zlib reports end of stream and seeks the
    file back over any bytes read past the end.
    """

    def __init__(self, f, compressed_size: int | None, read_chunk: int = 1 << 22):
        self.f = f
        self.remaining = compressed_size
        self.d = zlib.decompressobj(-15)
        self.buf = b""
        self.done = False
        self.read_chunk = read_chunk
        self.consumed = 0

    def readable(self) -> bool:
        return True

    def _fill(self) -> None:
        while not self.buf and not self.done:
            if self.d.unconsumed_tail:
                src = self.d.unconsumed_tail
            else:
                want = self.read_chunk if self.remaining is None else min(self.read_chunk, self.remaining)
                src = self.f.read(want) if want > 0 else b""
                self.consumed += len(src)
                if self.remaining is not None:
                    self.remaining -= len(src)
            if not src:
                self.buf = self.d.flush()
                self.done = True
                break
            self.buf = self.d.decompress(src, 1 << 24)
            if self.d.eof:
                unused = len(self.d.unused_data)
                if unused:
                    self.f.seek(-unused, 1)
                    self.consumed -= unused
                    if self.remaining is not None:
                        self.remaining += unused
                self.done = True

    def readinto(self, b) -> int:
        self._fill()
        n = min(len(b), len(self.buf))
        b[:n] = self.buf[:n]
        self.buf = self.buf[n:]
        return n

    def drain(self) -> None:
        """Consume the rest of the entry so the file is positioned after it."""
        while not self.done or self.buf:
            self.buf = b""
            self._fill()
            self.buf = b""


@dataclass
class ZipEntry:
    name: str
    method: int
    flag: int
    compressed_size: int | None  # None when only a data descriptor has it
    uncompressed_size: int | None
    zip64: bool
    stream: io.BufferedReader


def _parse_zip64(extra: bytes, csz: int, usz: int) -> tuple[int | None, int | None, bool]:
    """Return (compressed, uncompressed, is_zip64) from the extra field."""
    pos = 0
    while pos + 4 <= len(extra):
        hid, hlen = struct.unpack_from("<HH", extra, pos)
        body = extra[pos + 4 : pos + 4 + hlen]
        if hid == ZIP64_EXTRA_ID:
            off = 0
            u, c = usz, csz
            if usz == 0xFFFFFFFF and off + 8 <= len(body):
                u = struct.unpack_from("<Q", body, off)[0]
                off += 8
            if csz == 0xFFFFFFFF and off + 8 <= len(body):
                c = struct.unpack_from("<Q", body, off)[0]
                off += 8
            return c, u, True
        pos += 4 + hlen
    return csz, usz, False


def iter_entries(path: str | Path) -> Iterator[ZipEntry]:
    """Walk local file headers and yield each entry with an inflating stream.

    The caller may read as much of `entry.stream` as it likes; the rest is
    drained before moving on. Directory entries are skipped. Stops at the
    first non-local-header signature (central directory, or end of file).
    """
    with open(path, "rb") as f:
        while True:
            hdr = f.read(30)
            if len(hdr) < 30 or hdr[:4] != LOCAL_SIG:
                return
            (_, _ver, flag, method, _mt, _md, _crc, csz, usz, nlen, xlen) = struct.unpack(
                "<IHHHHHIIIHH", hdr
            )
            name = f.read(nlen).decode("utf-8", "replace")
            extra = f.read(xlen)
            csz64, usz64, is64 = _parse_zip64(extra, csz, usz)
            has_dd = bool(flag & 0x8)
            if name.endswith("/"):
                continue
            if method not in (0, 8):
                raise ValueError(f"unsupported compression method {method} for {name}")

            size_known = not has_dd or (csz64 not in (0, 0xFFFFFFFF))
            if method == 0:
                if not size_known:
                    raise ValueError(f"stored entry with unknown size: {name}")
                raw = _SliceStream(f, csz64)
                stream = io.BufferedReader(raw, 1 << 20)
                entry = ZipEntry(name, method, flag, csz64, usz64, is64, stream)
                yield entry
                raw.drain()
            else:
                raw = _InflateStream(f, csz64 if size_known else None)
                stream = io.BufferedReader(raw, 1 << 22)
                entry = ZipEntry(name, method, flag, csz64 if size_known else None, usz64 if size_known else None, is64, stream)
                yield entry
                raw.drain()

            if has_dd:
                # optional signature, then crc, then sizes (8 bytes each if zip64)
                sig = f.read(4)
                if sig != DESC_SIG:
                    f.seek(-4, 1)
                f.read(4)  # crc
                f.read(16 if is64 else 8)


class _SliceStream(io.RawIOBase):
    def __init__(self, f, size: int):
        self.f, self.remaining = f, size

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        n = min(len(b), self.remaining)
        if n <= 0:
            return 0
        data = self.f.read(n)
        b[: len(data)] = data
        self.remaining -= len(data)
        return len(data)

    def drain(self) -> None:
        if self.remaining > 0:
            self.f.seek(self.remaining, 1)
            self.remaining = 0


# ---------------------------------------------------------------------------
# Conversion of CGCS-GraphData.csv to column files
# ---------------------------------------------------------------------------

@dataclass
class ConvertResult:
    rows: int
    dropped: int
    blocks: int
    dropped_samples: list[str] = field(default_factory=list)
    skipped_entries: list[dict] = field(default_factory=list)
    dropped_by_reason: dict[str, int] = field(default_factory=dict)


ETYPE_MIN, ETYPE_MAX = 0, 6
# Bounds chosen from the data (our cleaning choice, recorded in meta.json):
# node ids are dense up to about 657,000 (the labelled nodes reach 657,396)
# and then only scattered fragment values appear (501 distinct source ids
# above 660,000 in 641 rows). |Time| is continuous up to about 5e9 and the
# next values are 1e10 and far beyond, in rows that are fragments.
ID_MIN, ID_MAX = 0, 660_000
TIME_ABS_MAX = 10**10


def _validate(df: pd.DataFrame, result: ConvertResult, max_samples: int) -> pd.DataFrame:
    """Drop rows that parsed as numbers but cannot be real records.

    The archive's malformed lines are fragments of several records run
    together. Many have four numeric leading fields and would pass a NaN
    check, but then carry an eType like 24429238 or a Target above 2^31.
    A row is kept only if eType is an integer in 0..6, Source and Target
    are integers within [ID_MIN, ID_MAX], and Time is an integer below
    TIME_ABS_MAX in magnitude. Each rejection reason is counted.
    """
    reasons = {
        "etype_not_in_0_6": ~((df["eType"] >= ETYPE_MIN) & (df["eType"] <= ETYPE_MAX) & (df["eType"] == np.floor(df["eType"]))),
        "id_out_of_range_or_non_integer": ~(
            (df["Source"] >= ID_MIN) & (df["Source"] <= ID_MAX) & (df["Source"] == np.floor(df["Source"]))
            & (df["Target"] >= ID_MIN) & (df["Target"] <= ID_MAX) & (df["Target"] == np.floor(df["Target"]))
        ),
        "time_non_integer_or_huge": ~((np.abs(df["Time"]) < TIME_ABS_MAX) & (df["Time"] == np.floor(df["Time"]))),
    }
    bad = np.zeros(len(df), dtype=bool)
    for name, m in reasons.items():
        m = m.to_numpy()
        result.dropped_by_reason[name] = result.dropped_by_reason.get(name, 0) + int(m.sum())
        bad |= m
    if bad.any() and len(result.dropped_samples) < max_samples:
        for _, row in df[bad].head(max_samples - len(result.dropped_samples)).iterrows():
            result.dropped_samples.append("implausible values: " + ",".join(str(v) for v in row.values))
    return df[~bad]


def _parse_block_fast(block: bytes) -> pd.DataFrame | None:
    """Numeric parse with the C engine. Returns None if any value is non-numeric."""
    try:
        return pd.read_csv(
            io.BytesIO(block),
            header=None,
            names=ALL_COLUMNS,
            usecols=list(KEEP_DTYPES),
            dtype={c: "float64" for c in KEEP_DTYPES},
            engine="c",
            on_bad_lines="skip",
            na_filter=True,
        )
    except ValueError:
        return None


def _parse_block_slow(block: bytes, samples: list[str], max_samples: int) -> pd.DataFrame:
    """String parse with coercion; collects samples of lines that will be dropped."""
    def bad(line):
        if len(samples) < max_samples:
            samples.append(",".join(line)[:200])
        return None

    df = pd.read_csv(
        io.BytesIO(block),
        header=None,
        names=ALL_COLUMNS,
        usecols=list(KEEP_DTYPES),
        dtype=str,
        engine="python",
        on_bad_lines=bad,
    )
    for c in KEEP_DTYPES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    ok = df[REQUIRED].notna().all(axis=1)
    if (~ok).any() and len(samples) < max_samples:
        for _, row in df[~ok].head(max_samples - len(samples)).iterrows():
            samples.append("non-numeric required field: " + ",".join(str(v) for v in row.values))
    return df[ok]


def convert_graph_entry(
    zip_path: str | Path,
    out_dir: str | Path,
    block_bytes: int = 64 << 20,
    max_samples: int = 20,
    progress=None,
) -> ConvertResult:
    """Stream CGCS-GraphData.csv out of the archive into column files.

    Writes <out_dir>/<col>.bin for each column in KEEP_DTYPES and
    <out_dir>/meta.json. Rows missing any of Source, eType, Target, Time, or
    with the wrong number of fields, are dropped and counted.
    """
    zip_path, out_dir = Path(zip_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = ConvertResult(rows=0, dropped=0, blocks=0)
    found = False
    for entry in iter_entries(zip_path):
        if entry.name != GRAPH_ENTRY:
            result.skipped_entries.append(
                {"name": entry.name, "compressed_size": entry.compressed_size, "uncompressed_size": entry.uncompressed_size}
            )
            continue
        found = True
        _convert_stream(entry.stream, out_dir, block_bytes, max_samples, result, progress)
    if not found:
        raise FileNotFoundError(f"{GRAPH_ENTRY} not found in {zip_path}")
    meta = {
        "source_url": SOURCE_URL,
        "source_file": str(zip_path),
        "entry": GRAPH_ENTRY,
        "converted_on": date.today().isoformat(),
        "rows": result.rows,
        "dropped_malformed_rows": result.dropped,
        "dropped_by_reason": result.dropped_by_reason,
        "validation": {"etype_range": [ETYPE_MIN, ETYPE_MAX], "id_range": [ID_MIN, ID_MAX], "time_abs_max": TIME_ABS_MAX},
        "dropped_samples": result.dropped_samples,
        "columns": list(KEEP_DTYPES),
        "dtypes": {c: dt.str for c, dt in KEEP_DTYPES.items()},
        "dropped_columns": [c for c in ALL_COLUMNS if c not in KEEP_DTYPES],
        "missing_location_value": -1,
        "skipped_entries": result.skipped_entries,
        "note": "Rows lacking a numeric Source, eType, Target or Time, with the wrong field count, or with implausible values (see validation) were dropped. Supplied data otherwise unchanged.",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return result


def _convert_stream(stream, out_dir: Path, block_bytes: int, max_samples: int, result: ConvertResult, progress) -> None:
    files = {c: open(out_dir / f"{c}.bin", "wb") for c in KEEP_DTYPES}
    try:
        header = stream.readline()
        cols = header.decode("utf-8", "replace").strip().split(",")
        if cols != ALL_COLUMNS:
            raise ValueError(f"unexpected header: {cols}")
        remainder = b""
        while True:
            chunk = stream.read(block_bytes)
            if not chunk and not remainder:
                break
            data = remainder + chunk
            if chunk:
                cut = data.rfind(b"\n")
                if cut < 0:
                    remainder = data
                    continue
                block, remainder = data[: cut + 1], data[cut + 1 :]
            else:
                block, remainder = data, b""
                if not block.endswith(b"\n"):
                    block += b"\n"
            if not block.strip():
                continue
            n_lines = block.count(b"\n")
            df = _parse_block_fast(block)
            if df is not None:
                ok = df[REQUIRED].notna().all(axis=1)
                if (~ok).any():
                    df = df[ok]
                # samples for field-count failures are not available from the C engine
            else:
                df = _parse_block_slow(block, result.dropped_samples, max_samples)
            n_parsed = len(df)
            df = _validate(df, result, max_samples)
            result.dropped_by_reason["field_count_or_missing_required"] = (
                result.dropped_by_reason.get("field_count_or_missing_required", 0) + (n_lines - n_parsed)
            )
            dropped = n_lines - len(df)
            result.dropped += dropped
            result.rows += len(df)
            result.blocks += 1
            for c, dt in KEEP_DTYPES.items():
                v = df[c].to_numpy()
                if c.endswith("Location"):
                    v = np.where(np.isnan(v), -1, v)
                v.astype(dt).tofile(files[c])
            if progress is not None:
                progress(result)
    finally:
        for h in files.values():
            h.close()
