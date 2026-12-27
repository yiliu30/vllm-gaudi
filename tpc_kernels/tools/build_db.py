import argparse, subprocess, sys, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

def run(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0 and "warning" not in r.stderr.lower():
        pass
    return r

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)      # .../1cat_csrc/deepseek_v4
    ap.add_argument("--db", required=True)       # build dir
    ap.add_argument("--out", required=True)      # output .so path
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    src = Path(a.src).resolve(); db = Path(a.db).resolve(); out = Path(a.out).resolve()
    db.mkdir(parents=True, exist_ok=True); out.parent.mkdir(parents=True, exist_ok=True)
    objdir = db / "obj"; objdir.mkdir(exist_ok=True)
    stub = db / "stub"; stub.mkdir(exist_ok=True)
    (stub / "gc_interface.h").write_text("")
    kernels = sorted((src / "kernels").glob("*.c"))
    print("kernels", len(kernels))
    # 1) tpc-clang -> .o in objdir
    def cc(k):
        obj = objdir / (k.stem + ".o")
        cmd = ["/opt/habanalabs/bin/tpc-clang", "-Wall", "-Werror", "-O2", "-march=gaudi3",
               "-I", "/usr/include/habanalabs", "-I", str(src / "include"),
               "-I", str(src.parent / "flashinfer_gaudi" / "kernels"),
               "-c", str(k), "-o", str(obj)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return (k.name, r.returncode, r.stderr[-1500:])
    fails=[]; ok=0
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for n, rc, err in ex.map(cc, kernels):
            if rc == 0: ok += 1
            else: fails.append((n, err))
    print(f"tpc ok={ok} fail={len(fails)}")
    for n, err in fails[:5]: print("FAIL", n, err)
    if fails: return 1
    # 2) objcopy each .o (run in objdir with ./name.o like CMake) -> name_embedded.o
    def emb(k):
        name = k.stem + ".o"
        r = subprocess.run(["objcopy", "-I", "binary", "-O", "elf64-x86-64", "-B", "i386:x86-64",
                            f"./{name}", f"{k.stem}_embedded.o"], cwd=objdir, capture_output=True, text=True)
        return (k.name, r.returncode, r.stderr[-500:])
    fails=[]; ok=0
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for n, rc, err in ex.map(emb, kernels):
            if rc == 0: ok += 1
            else: fails.append((n, err))
    print(f"objcopy ok={ok} fail={len(fails)}")
    for n, err in fails[:5]: print("FAIL", n, err)
    if fails: return 1
    # 3) compile host cpp
    host_srcs = sorted((src / "host").glob("*.cpp"))
    def hostcc(h):
        obj = db / (h.stem + ".host.o")
        cmd = ["g++", "-std=c++17", "-O2", "-fPIC", "-Wall", "-Wextra", "-fno-strict-aliasing",
               "-I", str(src / "host"), "-I", str(src / "include"), "-I", "/usr/include/habanalabs",
               "-I", "/usr/include/habanalabs/hl_logger", "-I", str(stub),
               "-c", str(h), "-o", str(obj)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return (h.name, r.returncode, r.stderr[-2000:])
    fails=[]; ok=0
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for n, rc, err in ex.map(hostcc, host_srcs):
            if rc == 0: ok += 1
            else: fails.append((n, err))
    print(f"host ok={ok} fail={len(fails)}")
    for n, err in fails[:5]: print("FAIL", n, err)
    if fails: return 1
    # 4) link
    objs = [str(db / (h.stem + ".host.o")) for h in host_srcs]
    objs += [str(objdir / (k.stem + "_embedded.o")) for k in kernels]
    r = subprocess.run(["g++", "-shared", "-o", str(out)] + objs + ["-ldl"], capture_output=True, text=True)
    print("link rc", r.returncode, r.stderr[-2000:])
    if r.returncode != 0: return 1
    print("built", out, out.stat().st_size)
    return 0

if __name__ == "__main__":
    sys.exit(main())
