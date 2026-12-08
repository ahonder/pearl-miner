"""llmjob CUDA cekirdegini (github.com/super3/llmjob, MIT) bizim ince katmanimizla (native/pl_shim.cpp) paylasimli
kutuphane olarak derler ve rotasyon katlamasi cubin'lerini uretir. Cikti <out>/ altina:
  libpearl_llm.so (Linux) | pearl_llm.dll (Windows), pearl_rot_sm86.cubin, pearl_rot_sm89.cubin, pearl_rot_sm120.cubin

Kullanim:
  python tools/build_llmjob.py <out> linux      # Ubuntu runner: .so ubuntu20.04 docker icinde (glibc 2.31, HiveOS),
                                                # cubin'ler CUDA 12.8 (sm_86/89) ve 13.3 (sm_120) ile (llmjob'un .ref'leri)
  python tools/build_llmjob.py <out> windows    # MSVC ortaminda (vcvars64) nvcc ile pearl_llm.dll
Hata olursa eski cekirdekle devam edilir (madenci kutuphaneyi bulamazsa eski motoru kullanir); bu yuzden cikis kodu 0."""
import os, shutil, subprocess, sys, tarfile, tempfile, urllib.request

LLMJOB_COMMIT = "2afa7ebeb83221e5ba05958342222ccd53752007"
HERE = os.path.dirname(os.path.abspath(__file__))
SHIM = os.path.join(HERE, "..", "native", "pl_shim.cpp")
GENCODE = ["-gencode", "arch=compute_86,code=sm_86", "-gencode", "arch=compute_89,code=sm_89",
           "-gencode", "arch=compute_120,code=[sm_120,compute_120]"]
DOCKER_IMG = "nvidia/cuda:12.8.1-devel-ubuntu20.04"


def sh(cmd, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, **kw).returncode


def fetch(dst):
    url = f"https://github.com/super3/llmjob/archive/{LLMJOB_COMMIT}.tar.gz"
    tgz = os.path.join(dst, "llmjob.tgz")
    urllib.request.urlretrieve(url, tgz)
    with tarfile.open(tgz) as t:
        t.extractall(dst)
    os.remove(tgz)
    native = os.path.join(dst, f"llmjob-{LLMJOB_COMMIT}", "earn", "native")
    patch(native)
    return native


# Rotasyon katlamasinin k'si llmjob'da 65536'ya sabit (kapi: PEARL_ROT_K ve card_k'nin "return 65536u").
# Cekirdek k'yi parametre olarak alir (chunks = k/128); kapiyi PEARL_ROT_K ortam degiskenine aciyoruz:
# 16384 / 32768 / 65536. Kucuk k: havuzun dogrulamasi ve kanit k ile orantili kisalir. Her pay yerelde dogrulanir.
ROT_K_EXPR = ('([]{ const char *e_ = getenv("PEARL_ROT_K"); unsigned long v_ = e_ ? strtoul(e_, nullptr, 10) : 65536ul;'
              ' return (uint32_t)((v_ == 16384ul || v_ == 32768ul || v_ == 65536ul) ? v_ : 65536ul); }())')


def patch(native):
    src = os.path.join(native, "src")
    f = os.path.join(src, "pearl_host_rot.inc")
    s = open(f, encoding="utf-8").read()
    assert "#define PEARL_ROT_K 65536u" in s
    open(f, "w", encoding="utf-8", newline="\n").write(s.replace("#define PEARL_ROT_K 65536u", "#define PEARL_ROT_K " + ROT_K_EXPR))
    f = os.path.join(src, "pearl_host.cu")
    s = open(f, encoding="utf-8").read()
    old = 'snprintf(note, note_len, "rotation fold");\n      return 65536u;'
    assert old in s
    open(f, "w", encoding="utf-8", newline="\n").write(s.replace(old, old.replace("return 65536u;", "return " + ROT_K_EXPR + ";")))


def nvcc_cmds(nvcc, src, shim, outlib, fpic, libs):
    o = []
    common = [nvcc, "-O3", "-std=c++17", "-cudart", "static"] + fpic
    o.append(common + GENCODE + ["-c", f"{src}/pearl_kernel.cu", "-o", "pk.o"])
    o.append(common + GENCODE + ["-c", f"{src}/pearl_host.cu", "-o", "ph.o"])
    o.append(common + ["-I", src, "-c", shim, "-o", "ps.o"])
    o.append([nvcc, "-shared", "-cudart", "static", "pk.o", "ph.o", "ps.o", "-o", outlib] + libs)
    return o


def build_rot(native, nvcc, nvdisasm, arch, out):
    rd = os.path.join(native, "rot-" + arch)
    rc = sh([sys.executable, "-X", "utf8", "probes/hand89/build_rot.py", nvcc, nvdisasm, rd, "--arch", arch], cwd=native)
    name = "pearl_rot_" + arch.replace("_", "") + ".cubin"
    for cand in (name, name + ".unverified"):
        p = os.path.join(rd, cand)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(out, name))
            print(f"rot {arch}: {cand} ({'dogrulanmis' if cand == name else 'listede degil'}) rc={rc}", flush=True)
            return True
    print(f"rot {arch}: URETILEMEDI (rc={rc})", flush=True)
    return False


def apt_cuda(ver):
    root = f"/usr/local/cuda-{ver}"
    if not os.path.exists(f"{root}/bin/nvcc"):
        v = ver.replace(".", "-")
        sh(f"sudo apt-get install -y -qq cuda-nvcc-{v} cuda-nvdisasm-{v} cuda-cudart-dev-{v} >/dev/null", shell=True)
    return (f"{root}/bin/nvcc", f"{root}/bin/nvdisasm") if os.path.exists(f"{root}/bin/nvcc") else (None, None)


def linux(out):
    work = tempfile.mkdtemp(prefix="llmjob")
    native = fetch(work)
    shutil.copy(SHIM, os.path.join(native, "pl_shim.cpp"))
    # 1) paylasimli kutuphane: ubuntu20.04 (glibc 2.31) icinde, CUDA 12.8
    cmds = nvcc_cmds("nvcc", "src", "pl_shim.cpp", "libpearl_llm.so", ["-Xcompiler", "-fPIC"], ["-lrt", "-lpthread", "-ldl"])
    script = " && ".join(" ".join(c) for c in cmds)
    rc = sh(["docker", "run", "--rm", "-v", f"{native}:/w", "-w", "/w", DOCKER_IMG, "bash", "-c", script])
    if rc == 0 and os.path.exists(os.path.join(native, "libpearl_llm.so")):
        shutil.copy(os.path.join(native, "libpearl_llm.so"), out)
        sh(f"objdump -T {out}/libpearl_llm.so | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -3", shell=True)
    else:
        print("libpearl_llm.so DERLENEMEDI", flush=True)
    # 2) rotasyon cubin'leri
    n12, d12 = apt_cuda("12.8")
    if n12:
        build_rot(native, n12, d12, "sm_86", out)
        build_rot(native, n12, d12, "sm_89", out)
    n13, d13 = apt_cuda("13.3")
    if n13:
        build_rot(native, n13, d13, "sm_120", out)
        build_rot(native, n13, d13, "sm_120w", out)   # 96x512 bicimi: madenci kartta olcup secer
    lic = os.path.join(native, "..", "..", "LICENSE")
    if os.path.exists(lic):
        shutil.copy(lic, os.path.join(out, "LICENSE-llmjob.txt"))
    shutil.rmtree(work, ignore_errors=True)


def windows(out):
    work = tempfile.mkdtemp(prefix="llmjob")
    native = fetch(work)
    shutil.copy(SHIM, os.path.join(native, "pl_shim.cpp"))
    nvcc = shutil.which("nvcc") or "nvcc"
    for c in nvcc_cmds(nvcc, "src", "pl_shim.cpp", "pearl_llm.dll", ["-Xcompiler", "/EHsc"], []):
        if sh(c, cwd=native) != 0:
            print("pearl_llm.dll DERLENEMEDI", flush=True)
            return
    shutil.copy(os.path.join(native, "pearl_llm.dll"), out)
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "kernels")
    os.makedirs(out, exist_ok=True)
    try:
        (windows if (len(sys.argv) > 2 and sys.argv[2] == "windows") else linux)(out)
    except Exception as e:
        print("llmjob derlemesi basarisiz:", repr(e), flush=True)
    print("llmjob ciktilari:", sorted(f for f in os.listdir(out) if "llm" in f or f.startswith("pearl_rot")), flush=True)
