import argparse, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PYINC = "/usr/include/python3.12"
HF = "/usr/local/lib64/python3.12/site-packages/habana_frameworks/torch"
T1 = "/usr/local/lib64/python3.12/site-packages/torch/include"
T2 = "/usr/local/lib64/python3.12/site-packages/torch/include/torch/csrc/api/include"
BR = "/work/bridge_src"
BB = "/work/bridge_build"
D = "/work/bridge_deps"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default="/work/1cat_csrc/deepseek_v4/pytorch")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("sources", nargs="+")
    a = ap.parse_args()
    src = Path(a.src_dir); out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / (out.stem + "_obj"); tmp.mkdir(exist_ok=True)
    incs = [f"{HF}/include", T1, T2, PYINC, "/usr/include/habanalabs", "/usr/include/habanalabs/hl_logger",
            BR, f"{BR}/pytorch_helpers", f"{BR}/python_packages/habana_frameworks/torch/jit/csrc",
            f"{BR}/pytorch_helpers/habana_helpers/habana_serialization/include", BB,
            D, f"{D}/abseil-cpp-src", f"{D}/fmt-src/include", f"{D}/exprtk-src/include", f"{D}/nlohmann_json-src/include"]
    def cc(name):
        s = src / name
        obj = tmp / (s.stem + ".o")
        cmd = ["g++", "-std=c++20", "-O2", "-fPIC", "-DFMT_HEADER_ONLY=1", "-DGENERIC_HELPERS"]
        for i in incs: cmd += ["-I", i]
        cmd += ["-c", str(s), "-o", str(obj)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return (name, r.returncode, r.stderr[-2000:], obj)
    objs = []; fails = []
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for n, rc, err, obj in ex.map(cc, a.sources):
            if rc == 0: objs.append(str(obj))
            else: fails.append((n, err))
    print(f"compiled ok={len(objs)} fail={len(fails)}")
    for n, err in fails[:5]: print("FAIL", n, err)
    if fails: return 1
    cmd = ["g++", "-shared", "-o", str(out)] + objs + [f"-L{HF}/lib", f"-Wl,-rpath,{HF}/lib",
           "-lhabana_pytorch2_plugin", "-lhabana_pytorch_backend"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("link rc", r.returncode, r.stderr[-1500:])
    return r.returncode

if __name__ == "__main__":
    sys.exit(main())
