import sys,re
txt=open(sys.argv[1]).read()
txt=txt.split('After lowering to hw instructions:')[1].split('*** SHADER STATS')[0]
blocks=re.split(r'\n(?=BB\d+\n)',txt)
for b in blocks:
    lines=b.strip().split('\n')
    if not lines[0].startswith('BB'): continue
    kind=re.search(r'kind: ([^*]*)\*/',b)
    kind=kind.group(1).strip() if kind else ''
    ins=[l for l in lines[2:] if l.strip() and not l.strip().startswith('/*')]
    ops=[re.sub(r'^.*?=\s*','',l.strip()).split()[0] if '=' in l else l.strip().split()[0] for l in ins]
    vmem=sum(o.startswith('buffer_load') for o in ops)
    valu=sum(o.startswith('v_') for o in ops)
    wait=sum(o.startswith('s_waitcnt') for o in ops)
    if vmem>=8 or 'loop' in kind:
        print(f"{lines[0]:6} n={len(ops):4} vmem={vmem:3} valu={valu:4} waitcnt={wait:3} kind={kind}")
