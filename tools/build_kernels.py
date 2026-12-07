"""Madencinin CUDA modullerini nvcc ile fatbin'e derler (sm_86 RTX30, sm_89 RTX40, sm_120 RTX50 + PTX).
Kullanim: python tools/build_kernels.py <cikti_klasoru>"""
import os, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "miner"))
import kernels_src as KS
from minicupy import kernel_key

ARCHS = ["-gencode=arch=compute_86,code=sm_86", "-gencode=arch=compute_89,code=sm_89",
         "-gencode=arch=compute_120,code=[sm_120,compute_120]"]
out = sys.argv[1] if len(sys.argv) > 1 else "kernels"
os.makedirs(out, exist_ok=True)
nvcc = os.environ.get("NVCC", "nvcc")
mods = KS.all_modules() + KS.bench_modules()
seen = set()
for name, src, opts in mods:
    if kernel_key(src, tuple(opts)) in seen:
        continue
    seen.add(kernel_key(src, tuple(opts)))
    key = kernel_key(src, tuple(opts))
    nopts = []
    pr, kf = [], []
    for o in opts:
        if o == "--std=c++14":
            nopts.append("-std=c++14")
        elif o.startswith("--knob:"):          # ptxas ic ayari, PTX .pragma ile
            pr.append(o[len("--knob:"):])
        elif o.startswith("--kfile:"):         # ptxas ic ayari, ayar dosyasi ile
            kf.append(o[len("--kfile:"):])
        else:
            nopts.append(o)
    is_bench = (name, src, opts) not in KS.all_modules()
    nv = os.environ.get("NVCC13", nvcc) if "-DCC13" in opts else nvcc
    if "// SASS:" in src:   # el yazimi SASS (sm_86 cubin, tools/sasm/<ad>.cubin)
        tag = src.split("// SASS:")[1].split()[0]
        here = os.path.dirname(os.path.abspath(__file__))
        cub = os.path.join(here, "sasm", tag + ".cubin")
        if os.path.exists(cub):
            import shutil
            shutil.copy(cub, os.path.join(out, key + ".fatbin"))
            print("SASS el", tag, key, "kopyalandi", flush=True)
        else:
            print("SASS el", tag, "YOK", flush=True)
        continue
    if "// PATCH:" in src:   # SASS yama denemesi: yalniz sm_120 cubin
        mode = src.split("// PATCH:")[1].split()[0]
        base = src.split("\n// PATCH:")[0]
        with tempfile.TemporaryDirectory() as td:
            cu = os.path.join(td, name + ".cu"); open(cu, "w").write(base)
            cub = os.path.join(td, "k.cubin")
            arch = "sm_86" if mode.endswith("86") else ("sm_120a" if mode.startswith("c120") else "sm_120")
            r = subprocess.run([nvcc, "-cubin", "-O3", "-Xptxas", "-O3", "-arch=" + arch] + [o for o in opts if o.startswith("-D")] + ["-o", cub, cu])
            dst = os.path.join(out, key + ".fatbin")
            cuobj = os.path.join(os.path.dirname(nvcc), "cuobjdump") if os.path.dirname(nvcc) else "cuobjdump"
            here = os.path.dirname(os.path.abspath(__file__))
            if mode.startswith("c120ks"):   # k85 el siralamasi (tools/k85sched.py), ornek: c120ks69 -> lat=69
                ks = mode[6:].split(",")   # c120ks69,ren=0 -> lat=69 ren=0
                r2 = subprocess.run([sys.executable, os.path.join(here, "k85sched.py"), cub, dst, cuobj, "lat=" + ks[0]] + ks[1:]) if r.returncode == 0 else r
            elif mode.startswith("c120"):   # surucu testi (tools/sass120.py): none / brk / capz
                r2 = subprocess.run([sys.executable, os.path.join(here, "sass120.py"), cub, dst, mode[4:], cuobj]) if r.returncode == 0 else r
            elif mode.startswith("sched"):
                capx = mode[len("sched"):].replace("86", "").split("b")[0] or "1.0"
                env = dict(os.environ, SCHED_DEBUG="1") if mode.endswith("86") else dict(os.environ)
                if "b" in mode:
                    env["SCHED_MAXBLK"] = mode.split("b")[1].replace("86", "")
                r2 = subprocess.run([sys.executable, os.path.join(here, "sass_sched.py"), cub, dst, cuobj, capx], env=env) if r.returncode == 0 else r
            else:
                r2 = subprocess.run([sys.executable, os.path.join(here, "sass_patch.py"), cub, dst, mode, cuobj]) if r.returncode == 0 else r
            print("SASS yama", mode, key, "->", "tamam" if r2.returncode == 0 else "HATA", flush=True)
            if r2.returncode != 0 and os.path.exists(dst):
                os.remove(dst)
        continue
    with tempfile.TemporaryDirectory() as td:
        cu = os.path.join(td, name + ".cu")
        csrc = src
        if pr:
            i = csrc.index("{", csrc.index('extern "C" __global__'))
            csrc = csrc[:i + 1] + "".join('\n  asm volatile(".pragma \\"%s\\";");' % x for x in pr) + csrc[i + 1:]
        if kf:
            kp = os.path.join(td, "knobs.txt")
            open(kp, "w").write("[knobs]\n" + "\n".join(kf) + "\n")
            nopts += ["-Xptxas", "-knobs-file," + kp]
        open(cu, "w").write(csrc)
        dst = os.path.join(out, key + ".fatbin")
        archs = ARCHS
        if "--sm120a" in nopts:   # yalniz RTX 50'ye ozgu komutlar (ldmatrix .b8 vb.): tek hedef sm_120a
            nopts = [o for o in nopts if o != "--sm120a"]
            archs = ["-gencode=arch=compute_120a,code=sm_120a"]
        cmd = [nv, "-fatbin", "-O3", "-Xptxas", "-O3"] + archs + nopts + ["-o", dst, cu]
        print(name, key, " ".join(cmd[1:]), flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            if is_bench:
                print("  !! test varyanti derlenemedi, atlaniyor", flush=True)
                continue
            sys.exit(r.returncode)
        print("  ->", os.path.getsize(dst), "bayt", flush=True)
        try:
            import hashlib
            sass = subprocess.run([os.path.join(os.path.dirname(nv) or "", "cuobjdump") if os.path.dirname(nv) else "cuobjdump", "-sass", "-arch", "sm_86", dst],
                                  capture_output=True, text=True).stdout
            body = "\n".join(l.split("*/")[1] if "*/" in l else l for l in sass.splitlines() if "/*" in l)
            print("  SASS sm_86 ozeti:", hashlib.md5(body.encode()).hexdigest()[:12], "satir", body.count("\n"), flush=True)
            cuo = os.path.join(os.path.dirname(nv) or "", "cuobjdump") if os.path.dirname(nv) else "cuobjdump"
            ru = subprocess.run([cuo, "-res-usage", dst], capture_output=True, text=True).stdout
            for l in ru.splitlines():
                if "REG" in l or "arch" in l:
                    print("   ", l.strip()[:160], flush=True)
            if not is_bench:   # CuAssembler sm_120 calismasi icin: tum SASS CI kaydina (SASSDUMP| onekiyle)
                print("SASSDUMP|==== %s %s" % (name, key), flush=True)
                for l in subprocess.run([cuo, "-sass", dst], capture_output=True, text=True).stdout.splitlines():
                    print("SASSDUMP|" + l)
                sys.stdout.flush()
            for ar in ("sm_86", "sm_120"):
                sa = subprocess.run([cuo, "-sass", "-arch", ar, dst], capture_output=True, text=True).stdout
                print("    %s LDL %d STL %d" % (ar, sa.count(" LDL"), sa.count(" STL")), flush=True)
        except Exception as e:
            print("  SASS ozeti alinamadi", e)
# sonda: RTX 50'de 64 bit XOR tek komut mu? (hash maliyeti icin bilgi; yalniz CI kaydina)
try:
    with tempfile.TemporaryDirectory() as td:
        cu = os.path.join(td, "p.cu"); cub = os.path.join(td, "p.cubin")
        open(cu, "w").write('extern "C" __global__ void probe(unsigned long long* o, const unsigned long long* a) {\n'
                            '  unsigned long long x = a[threadIdx.x], y = a[threadIdx.x + 32], z = a[threadIdx.x + 64], w = a[threadIdx.x + 96];\n'
                            '  o[threadIdx.x] = x ^ y ^ z ^ w; }\n')
        subprocess.run([nvcc, "-cubin", "-O3", "-arch=sm_120a", "-o", cub, cu])
        cuo = os.path.join(os.path.dirname(nvcc), "cuobjdump") if os.path.dirname(nvcc) else "cuobjdump"
        for l in subprocess.run([cuo, "-sass", cub], capture_output=True, text=True).stdout.splitlines():
            if "LOP" in l or "XOR" in l:
                print("SONDA64|" + l.strip()[:120])
except Exception as e:
    print("sonda hatasi", e)
print("tamam")


# ---- uretim k68: sm_86 kodu el yazimi SASS (tools/sasm/t4f.cubin) ile degistirilir --------------
# Yalnizca nvcc'nin urettigi sm_86 cubin'i, el SASS'in temel aldigi cubin ile bayt bayt ayniysa (md5).
def _patch_sm86(fatbin, hand, base_md5):
    import hashlib, glob, shutil
    bindir = os.path.dirname(shutil.which(nvcc) or nvcc)
    cuo = os.path.join(bindir, "cuobjdump") if bindir else "cuobjdump"
    fb = os.path.join(bindir, "fatbinary") if bindir else "fatbinary"
    with tempfile.TemporaryDirectory() as td:
        subprocess.run([cuo, "-xelf", "all", os.path.abspath(fatbin)], cwd=td, check=True, capture_output=True)
        subprocess.run([cuo, "-xptx", "all", os.path.abspath(fatbin)], cwd=td, check=True, capture_output=True)
        el = {re.search(r"sm_(\d+)", f).group(1): f for f in glob.glob(os.path.join(td, "*.cubin"))}
        px = glob.glob(os.path.join(td, "*.ptx"))
        if "86" not in el:
            print("SASS uretim: sm_86 yok, atlandi", flush=True); return
        md5 = hashlib.md5(open(el["86"], "rb").read()).hexdigest()
        if md5 != base_md5:
            print("SASS uretim: sm_86 temel cubin degismis (%s), el SASS UYGULANMADI" % md5, flush=True); return
        args = [fb, "-64", "--create=" + os.path.join(td, "new.fatbin"), "--image3=kind=elf,sm=86,file=" + hand]
        for sm, f in sorted(el.items()):
            if sm != "86":
                args.append("--image3=kind=elf,sm=%s,file=%s" % (sm, f))
        for f in px:
            sm = re.search(r"sm_(\d+)", f).group(1)
            args.append("--image3=kind=ptx,sm=%s,file=%s" % (sm, f))
        subprocess.run(args, check=True)
        shutil.copy(os.path.join(td, "new.fatbin"), fatbin)
        print("SASS uretim: k68 sm_86 -> t4f (", ", ".join(sorted(el)), "+ ptx", len(px), ")", flush=True)


import re
_here = os.path.dirname(os.path.abspath(__file__))
for name, src, opts in KS.all_modules():
    if name == "main_k68":
        _fb = os.path.join(out, kernel_key(src, tuple(opts)) + ".fatbin")
        if os.path.exists(_fb) and os.environ.get("NO_HAND_SASS") != "1":
            _patch_sm86(_fb, os.path.join(_here, "sasm", "t4f.cubin"), "74bd502bb574541ac3f284eabf5a5e3d")

# llmjob cekirdegi (MIT) + rotasyon katlamasi: miner/llm_core.py bunu kullanir, yoksa eski cekirdege doner
if sys.platform.startswith("linux") and os.environ.get("NO_LLMJOB") != "1":
    subprocess.run([sys.executable, os.path.join(_here, "build_llmjob.py"), out, "linux"])
