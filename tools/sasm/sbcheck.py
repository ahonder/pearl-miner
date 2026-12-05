"""Statik skorbord denetimi (sm_86 cuasm): bariyersiz (W-) degisken gecikmeli komutun sonucunu
okuyan komut, o komutu kapsayan bir bariyeri beklemeli. Kapsam: ayni siniftaki (MIO: LDS/LDSM, LG: LDG)
sonraki ilk bariyerli komut (ptxas'in sirali tamamlanma varsayimi)."""
import re, sys
def parse(path):
    ins=[]
    for l in open(path):
        m=re.search(r"\[B([-0-5]{6}):R(.):W(.):(.):S(\d\d)\]\s+/\*([0-9a-f]{4})\*/\s+(.*?)\s*;",l)
        if m:
            wait={int(c) for c in m.group(1) if c!='-'}
            ins.append(dict(off=int(m.group(6),16),wait=wait,rb=m.group(2),wb=m.group(3),t=m.group(7)))
    return ins
def regs(t, dest):
    t=re.sub(r'^@!?U?P\w+\s+','',t); op=t.split()[0]; rest=t[len(op):]
    args=[a.strip() for a in re.split(r",(?![^\[]*\])",rest)]
    w=4 if ('.128' in op or op.startswith('LDSM')) else 2 if '.64' in op else 1
    if dest:
        m=re.match(r'R(\d+)',args[0]) if args and args[0] else None
        return set(range(int(m.group(1)),int(m.group(1))+w)) if m and not op.startswith(('ST','BAR','BRA')) else set()
    s=set()
    for a in (args[1:] if not op.startswith(('ST',)) else args):
        for r in re.findall(r'R(\d+)(\.64)?',a):
            b=int(r[0]); n=2 if r[1] or ('IMMA' in op and a is args[2] and False) else 1
            if 'IMMA' in op:
                n={1:4,2:2,3:4}.get(args.index(a),1)
            s|=set(range(b,b+n))
    return s
def cls(t):
    op=re.sub(r'^@!?U?P\w+\s+','',t).split()[0]
    if op.startswith(('LDS','LDSM')): return 'mio'
    if op.startswith(('LDG',)): return 'lg'
    return None
def check(path):
    I=parse(path); bad=0
    for i,x in enumerate(I):
        c=cls(x['t'])
        if not c: continue
        d=regs(x['t'],True)
        bar=None if x['wb']=='-' else int(x['wb'])
        if bar is None:
            for y in I[i+1:]:
                if cls(y['t'])==c and y['wb']!='-': bar=int(y['wb']); break
        # ilk okuyucu/yazici
        for y in I[i+1:i+200]:
            u=regs(y['t'],False)|regs(y['t'],True)
            if d & u:
                if bar not in y['wait']:
                    # ara komutlardan biri bu bariyeri beklediyse tamam
                    j=I.index(y); ok=any(bar in z['wait'] for z in I[i+1:j])
                    if not ok:
                        print("UYARI %04x %s -> %04x %s (bariyer %s beklenmiyor)"%(x['off'],x['t'][:40],y['off'],y['t'][:40],bar)); bad+=1
                break
    print(path,"uyari:",bad)
for p in sys.argv[1:]: check(p)
