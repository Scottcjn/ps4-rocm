#!/usr/bin/env python3
# Per-function count of gfx7 FLAT-pattern dwords (bits[31:26]=0b110111) in an AMDGPU ELF.
import struct, collections, sys
b=open(sys.argv[1],'rb').read()
shoff,=struct.unpack_from('<Q',b,0x28); es,n,si=struct.unpack_from('<HHH',b,0x3A)
sh=[struct.unpack_from('<IIQQQQIIQQ',b,shoff+i*es) for i in range(n)]
nm=lambda off,i: b[off+i:b.index(b'\0',off+i)].decode()
shstr=sh[si][4]; ti,t=[(i,s) for i,s in enumerate(sh) if nm(shstr,s[0])=='.text'][0]
sy=[s for s in sh if s[1]==2][0]; st=sh[sy[6]][4]; funcs=[]
for k in range(sy[5]//24):
    a,info,o,ndx,val,size=struct.unpack_from('<IBBHQQ',b,sy[4]+k*24)
    if ndx==ti and (info&0xf)==2 and size: funcs.append((val,size,nm(st,a)))
c=collections.Counter(); tot=0
for off in range(0,t[5],4):
    w,=struct.unpack_from('<I',b,t[4]+off)
    if w>>26==0x37:
        tot+=1; addr=t[3]+off; f=[x for v,z,x in funcs if v<=addr<v+z]; c[f[0] if f else '?']+=1
print(f"{sys.argv[1]}: text dwords={t[5]//4} FLAT-pattern={tot}", dict(c.most_common()))
