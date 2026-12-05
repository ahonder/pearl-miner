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
            arch = "sm_86" if mode.endswith("86") else "sm_120"
            r = subprocess.run([nvcc, "-cubin", "-O3", "-Xptxas", "-O3", "-arch=" + arch] + [o for o in opts if o.startswith("-D")] + ["-o", cub, cu])
            dst = os.path.join(out, key + ".fatbin")
            cuobj = os.path.join(os.path.dirname(nvcc), "cuobjdump") if os.path.dirname(nvcc) else "cuobjdump"
            here = os.path.dirname(os.path.abspath(__file__))
            if mode.startswith("sched"):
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
        cmd = [nv, "-fatbin", "-O3", "-Xptxas", "-O3"] + ARCHS + nopts + ["-o", dst, cu]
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
            for ar in ("sm_86", "sm_120"):
                sa = subprocess.run([cuo, "-sass", "-arch", ar, dst], capture_output=True, text=True).stdout
                print("    %s LDL %d STL %d" % (ar, sa.count(" LDL"), sa.count(" STL")), flush=True)
        except Exception as e:
            print("  SASS ozeti alinamadi", e)
print("tamam")
