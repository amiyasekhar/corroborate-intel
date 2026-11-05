"""Read a ZIP whose central directory is missing by walking local file headers.
Usage: python stream_zip.py ZIP OUTDIR [--max-full-bytes N]
Small entries are written fully; large entries are written as a head sample plus line count.
"""
import os, struct, sys, zlib
zp, outdir = sys.argv[1], sys.argv[2]
MAXFULL = int(sys.argv[3]) if len(sys.argv) > 3 else 200_000_000
os.makedirs(outdir, exist_ok=True)
f = open(zp, 'rb')
CH = 1 << 22
while True:
    hdr = f.read(30)
    if len(hdr) < 30 or hdr[:4] != b'PK\x03\x04':
        print('stop at', f.tell() - len(hdr), hdr[:4]); break
    _, ver, flag, method, _, _, crc, csz, usz, nlen, xlen = struct.unpack('<IHHHHHIIIHH', hdr)
    name = f.read(nlen).decode('utf-8', 'replace'); f.read(xlen)
    if name.endswith('/'):
        continue
    d = zlib.decompressobj(-15) if method == 8 else None
    out_path = os.path.join(outdir, name.replace('/', '__'))
    total, lines, head = 0, 0, bytearray()
    full = open(out_path, 'wb')
    leftover = b''
    while True:
        if d is None:
            raise SystemExit('stored entries not handled: ' + name)
        buf = d.unconsumed_tail or f.read(CH)
        if not buf and not d.unconsumed_tail:
            break
        chunk = d.decompress(buf)
        total += len(chunk); lines += chunk.count(b'\n')
        if total <= MAXFULL:
            full.write(chunk)
        elif len(head) == 0:
            full.close(); os.rename(out_path, out_path + '.partial_head')
        if d.eof:
            # rewind unused bytes
            f.seek(-len(d.unused_data), 1)
            break
    if not full.closed: full.close()
    if flag & 8:  # data descriptor (optional signature), zip64 sizes 8 bytes
        sig = f.read(4)
        if sig == b'PK\x07\x08':
            f.read(4 + (16 if csz == 0xFFFFFFFF else 8))
        else:
            f.seek(-4, 1); f.read(4 + (16 if csz == 0xFFFFFFFF else 8))
    print(f'{name}\t{total/1e6:.1f} MB\t{lines} lines', flush=True)
