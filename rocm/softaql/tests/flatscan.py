#!/usr/bin/env python3
"""Conservative FLAT check for gfx7 code objects (LLVM can't disassemble SI/CI).
Every gfx7 FLAT instruction's first dword has bits[31:26] = 0b110111. Scanning every dword
of every executable section: 0 hits proves no FLAT; a hit may be a literal or 2nd dword."""
import struct, sys
def text_sections(b):
    shoff, = struct.unpack_from('<Q', b, 0x28); shentsize, shnum, shstrndx = struct.unpack_from('<HHH', b, 0x3A)
    sh = [struct.unpack_from('<IIQQQQIIQQ', b, shoff + i*shentsize) for i in range(shnum)]
    strtab = sh[shstrndx]
    for name, typ, flags, addr, off, size, *_ in sh:
        if flags & 0x4:  # SHF_EXECINSTR
            n = b[strtab[4]+name:b.index(b'\0', strtab[4]+name)].decode()
            yield n, b[off:off+size]
rc = 0
for f in sys.argv[1:]:
    b = open(f, 'rb').read(); assert b[:4] == b'\x7fELF'
    for n, data in text_sections(b):
        words = struct.unpack_from('<%dI' % (len(data)//4), data)
        hits = [i*4 for i, w in enumerate(words) if (w >> 26) == 0x37]
        print(f"{f} {n}: {len(words)} dwords, FLAT-pattern words = {len(hits)}" + (f" at {hits[:8]}" if hits else ""))
        rc |= bool(hits)
sys.exit(rc)
