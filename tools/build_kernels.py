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
        except Exception as e:
            print("  SASS ozeti alinamadi", e)
print("tamam")
