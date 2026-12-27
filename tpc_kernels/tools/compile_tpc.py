import argparse, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--march", default="gaudi3")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--inc", action="append", default=[])
    a = ap.parse_args()
    src = Path(a.src).resolve()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    cc = "/opt/habanalabs/bin/tpc-clang"
    kernels = sorted((src / "kernels").glob("*.c"))
    incs = [p for p in a.inc] + [str(src / "include"), str(src.parent / "flashinfer_gaudi" / "kernels")]
    def build(k):
        obj = out / (k.stem + ".o")
        cmd = [cc, "-Wall", "-Werror", "-O2", f"-march={a.march}"]
        for i in incs: cmd += ["-I", i]
        cmd += ["-c", str(k), "-o", str(obj)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return (k.name, r.returncode, r.stderr[-2000:])
    fails = []; oks = 0
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for name, rc, err in ex.map(build, kernels):
            if rc == 0: oks += 1
            else: fails.append((name, err))
    print(f"total={len(kernels)} ok={oks} fail={len(fails)}")
    for name, err in fails[:10]:
        print(f"--- FAIL {name}\n{err}")
    (out / "fails.txt").write_text("\n".join(n for n, _ in fails))
    return 0 if not fails else 1

if __name__ == "__main__":
    sys.exit(main())
