"""Run forge experiments on Kaggle (the user's MAIN account only), two at a time on the 2xT4 machine.

  python -m ouroboros.forge.kaggle_job push   --job smoke1 --preset smoke
  python -m ouroboros.forge.kaggle_job status --job smoke1
  python -m ouroboros.forge.kaggle_job fetch  --job smoke1        -> runs/forge/kaggle/<job>/

The job script carries the exact code it runs (a zip of ouroboros/forge + config, base64-embedded), so every
Kaggle result is tied to a specific code version. Each experiment gets its own GPU (CUDA_VISIBLE_DEVICES).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import time
import zipfile
from pathlib import Path

from ..config import DATA_DIR, ROOT, RUNS_DIR
from .kmain import kaggle

USER = "mehulmathodia"
M05, M15 = "Qwen/Qwen2.5-Coder-0.5B-Instruct", "Qwen/Qwen2.5-Coder-1.5B-Instruct"
PRESETS = {
    "smoke": [{"run": "k_smoke_mbpp", "kind": "mbpp", "model": M05, "seed": 0, "iterations": 1, "gpu": 0, "smoke": True},
              {"run": "k_smoke_kod", "kind": "kod", "model": M05, "seed": 0, "iterations": 1, "gpu": 1, "smoke": True}],
    "scale15": [{"run": "k15_mbpp_s0", "kind": "mbpp", "model": M15, "seed": 0, "iterations": 3, "gpu": 0},
                {"run": "k15_kod_s0", "kind": "kod", "model": M15, "seed": 0, "iterations": 3, "gpu": 1}],
}

BOOT = r'''
import base64, glob, io, json, os, shutil, subprocess, sys, time, zipfile
W = "/kaggle/working/ouro"
os.makedirs(W, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(W)
PLAN = json.loads(PLAN_JSON)
def log(m): print(time.strftime("%H:%M:%S"), m, flush=True)
log("installing vllm + peft")
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "peft"], capture_output=True, text=True)
log(f"pip rc={r.returncode} " + r.stderr[-1200:])
log(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
procs = []
for e in PLAN:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(e["gpu"]), PYTHONPATH=W, TOKENIZERS_PARALLELISM="false",
               HF_HUB_DISABLE_PROGRESS_BARS="1")
    cmd = [sys.executable, "-m", "ouroboros.forge.kaggle_exp", "--run", e["run"], "--kind", e["kind"], "--model",
           e["model"], "--seed", str(e["seed"]), "--iterations", str(e["iterations"])] + (["--smoke"] if e.get("smoke") else [])
    log("start " + " ".join(cmd[3:]))
    procs.append((e, subprocess.Popen(cmd, cwd=W, env=env, stdout=open(f"/kaggle/working/{e['run']}.log", "w"),
                                      stderr=subprocess.STDOUT)))
    time.sleep(90)    # stagger: both vLLM engines compiling at once on 4 vCPUs is slow
for e, p in procs:
    p.wait()
    log(f"{e['run']} exited with {p.returncode}")
for d in glob.glob(f"{W}/runs/forge/*"):
    out = f"/kaggle/working/results/{os.path.basename(d)}"
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(d + "/*"):
        if os.path.isfile(f):
            shutil.copy(f, out)
shutil.rmtree(W, ignore_errors=True)   # keep the output small: results + logs only
log("done")
'''


def _payload() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["ouroboros/__init__.py", "ouroboros/config.py"] + \
                 [str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "ouroboros" / "forge").glob("*.py")
                  if p.name not in ("kmain.py", "kaggle_job.py")]:      # local-only (account handling)
            z.write(ROOT / f, f)
        for f in ("mbpp.jsonl", "HumanEval.jsonl.gz", "kodcode_broken_refs.json"):
            if (DATA_DIR / f).exists():
                z.write(DATA_DIR / f, f"data/{f}")
        z.writestr("runs/.keep", "")
    return base64.b64encode(buf.getvalue()).decode()


def job_dir(job: str) -> Path:
    return RUNS_DIR / "forge" / "kaggle" / job


def push(job: str, preset: str) -> None:
    d = job_dir(job)
    d.mkdir(parents=True, exist_ok=True)
    plan = PRESETS[preset]
    script = f"PAYLOAD = {_payload()!r}\nPLAN_JSON = {json.dumps(json.dumps(plan))}\n" + BOOT
    slug = f"ouroboros-forge-{job}"
    (d / "run.py").write_text(script, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "machine_shape": "",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1),
        encoding="utf-8")
    (d / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    p = kaggle("kernels", "push", "-p", str(d), "--accelerator", "NvidiaTeslaT4")
    print(p.stdout[-1500:], p.stderr[-1500:])


def status(job: str) -> str:
    p = kaggle("kernels", "status", f"{USER}/ouroboros-forge-{job}")
    return (p.stdout + p.stderr).strip()


def fetch(job: str) -> Path:
    out = job_dir(job) / "output"
    out.mkdir(parents=True, exist_ok=True)
    p = kaggle("kernels", "output", f"{USER}/ouroboros-forge-{job}", "-p", str(out), timeout=1800)
    print(p.stdout[-1500:], p.stderr[-800:])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "status", "fetch", "wait"])
    ap.add_argument("--job", required=True)
    ap.add_argument("--preset", default="smoke")
    a = ap.parse_args(argv)
    if a.cmd == "push":
        push(a.job, a.preset)
    elif a.cmd == "status":
        print(status(a.job))
    elif a.cmd == "fetch":
        fetch(a.job)
    elif a.cmd == "wait":                       # poll every 2 min until the job ends, then fetch
        while True:
            s = status(a.job)
            print(time.strftime("%H:%M"), s[-160:], flush=True)
            if any(w in s.lower() for w in ("complete", "error", "cancel")):
                break
            time.sleep(120)
        fetch(a.job)


if __name__ == "__main__":
    main()
