"""Stream VAST 2020 MC1 zip (no central directory) -> per-column binary files.
Big CSV entries become data/interim/vast2020/<entry>/<col>.bin (+ meta.json).
Small entries are written as-is to data/raw/vast/mc1_entries/.
Dropped: lat/lon columns (redundant with location ids for our purposes).
"""
import io, json, os, struct, sys, zlib
import numpy as np, pandas as pd

ZP = sys.argv[1]; SMALL = sys.argv[2]; BIG = sys.argv[3]
os.makedirs(SMALL, exist_ok=True); os.makedirs(BIG, exist_ok=True)
COLS = {'Source': np.int32, 'eType': np.int8, 'Target': np.int32, 'Time': np.int64,
        'Weight': np.float32, 'SourceLocation': np.int8, 'TargetLocation': np.int8}

class Inflate(io.RawIOBase):
    def __init__(self, f):
        self.f, self.d, self.buf, self.done = f, zlib.decompressobj(-15), b'', False
    def readable(self): return True
    def readinto(self, b):
        while not self.buf and not self.done:
            src = self.d.unconsumed_tail or self.f.read(1 << 22)
            self.buf = self.d.decompress(src, 1 << 24)
            if self.d.eof:
                self.f.seek(-len(self.d.unused_data), 1); self.done = True
            elif not src:
                self.done = True
        n = min(len(b), len(self.buf)); b[:n] = self.buf[:n]; self.buf = self.buf[n:]; return n

f = open(ZP, 'rb')
while True:
    hdr = f.read(30)
    if len(hdr) < 30 or hdr[:4] != b'PK\x03\x04':
        print('end of entries at', f.tell() - len(hdr), flush=True); break
    _, ver, flag, method, _, _, crc, csz, usz, nlen, xlen = struct.unpack('<IHHHHHIIIHH', hdr)
    name = f.read(nlen).decode('utf-8', 'replace'); f.read(xlen)
    if name.endswith('/'): continue
    assert method == 8, name
    stream = io.BufferedReader(Inflate(f), 1 << 22)
    safe = name.replace('/', '__')
    if name.lower().endswith('.csv'):
        first = stream.peek(4096)[:4096].split(b'\n')[0].decode()
        header = first.strip().split(',')
        if set(COLS) <= set(header):
            out = os.path.join(BIG, safe.rsplit('.', 1)[0]); os.makedirs(out, exist_ok=True)
            fhs = {c: open(os.path.join(out, c + '.bin'), 'wb') for c in COLS}
            rows = bad = 0
            for ch in pd.read_csv(stream, usecols=list(COLS), chunksize=4_000_000, dtype=str):
                for c in COLS:
                    ch[c] = pd.to_numeric(ch[c], errors='coerce')
                ok = ch[['Source', 'eType', 'Target', 'Time']].notna().all(axis=1)
                bad += int((~ok).sum()); ch = ch[ok]
                for c, dt in COLS.items():
                    v = ch[c]
                    if c.endswith('Location'): v = v.fillna(-1)
                    v.to_numpy().astype(dt).tofile(fhs[c])
                rows += len(ch)
            for h in fhs.values(): h.close()
            json.dump({'rows': rows, 'dropped_malformed_rows': bad, 'dtypes': {c: np.dtype(t).str for c, t in COLS.items()}},
                      open(os.path.join(out, 'meta.json'), 'w'))
            print(f'{name}\tBIG\t{rows} rows, dropped {bad} malformed', flush=True)
        else:
            data = stream.read(); open(os.path.join(SMALL, safe), 'wb').write(data)
            print(f'{name}\tsmall csv\t{len(data)} bytes header={header[:6]}', flush=True)
    else:
        data = stream.read(); open(os.path.join(SMALL, safe), 'wb').write(data)
        print(f'{name}\tfile\t{len(data)} bytes', flush=True)
    if flag & 8:
        sig = f.read(4)
        if sig != b'PK\x07\x08': f.seek(-4, 1)
        f.read(4 + (16 if csz == 0xFFFFFFFF else 8))
