"""Build a self-contained notebook that runs one forge experiment on Google Colab (free T4) or on Kaggle,
under whoever's account opens it. Code + data are embedded, so the notebook is all you need.

  python -m ouroboros.forge.portable          -> notebooks/forge_portable.ipynb

On Colab, results go to Google Drive (if mounted) after every stage, and a rerun resumes where it stopped,
because the loop records every finished stage in state.json.
"""
from __future__ import annotations

import json

from ..config import ROOT
from .kaggle_job import _payload


def _code(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def _md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def build() -> str:
    cells = [
        _md("""
# Ouroboros v2: forge (portable run)

A small code model improves its own weights by training on its own **verified** solutions (expert iteration),
then is examined on held-out MBPP and HumanEval. Runtime: GPU (T4 is enough).

1. Runtime → Change runtime type → **T4 GPU** (Colab) or Accelerator **GPU T4** (Kaggle).
2. Set the options in the next cell. First time: keep `SMOKE = True` for a ~10-minute end-to-end check.
3. Run all cells. Download `results.zip` at the end (or find it in Google Drive under `ouroboros_runs/`).
"""),
        _code("""
EXPERIMENT = "mbpp"          # "mbpp" = practice on MBPP;  "kod" = practice on 992 varied KodCode problems
MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
SEED = 0
ITERATIONS = 3
SMOKE = True                 # True: tiny task lists, 1 round (pipeline check). Set False for the real run.
USE_DRIVE = True             # Colab only: save progress to Google Drive so a disconnect doesn't lose it
"""),
        _code(f"PAYLOAD = {_payload()!r}"),
        _code("""
import base64, io, os, subprocess, sys, zipfile, shutil, glob
ON_KAGGLE = os.path.exists("/kaggle/working")
BASE = "/kaggle/working" if ON_KAGGLE else "/content"
W = f"{BASE}/ouro"
os.makedirs(W, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(W)
if not ON_KAGGLE and USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    runs = "/content/drive/MyDrive/ouroboros_runs"
    os.makedirs(runs, exist_ok=True)
    if os.path.isdir(f"{W}/runs") and not os.path.islink(f"{W}/runs"):
        shutil.rmtree(f"{W}/runs")
    if not os.path.exists(f"{W}/runs"):
        os.symlink(runs, f"{W}/runs")
print("installing vLLM + peft (about 5 minutes)...")
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "peft"], capture_output=True, text=True)
print("pip exit code", r.returncode, r.stderr[-800:])
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
"""),
        _code("""
run = f"{'smoke' if SMOKE else 'colab'}_{EXPERIMENT}_{MODEL.split('/')[-1]}_s{SEED}"
cmd = [sys.executable, "-m", "ouroboros.forge.kaggle_exp", "--run", run, "--kind", EXPERIMENT, "--model", MODEL,
       "--seed", str(SEED), "--iterations", str(ITERATIONS)] + (["--smoke"] if SMOKE else [])
env = dict(os.environ, PYTHONPATH=W, TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1",
           PYTHONUNBUFFERED="1")   # a piped child buffers its output; without this, "live progress" arrives in chunks
p = subprocess.Popen(cmd, cwd=W, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:          # live progress
    if "Loading weights" not in line:
        print(line, end="")
print("exit code", p.wait())
"""),
        _code("""
out = f"{BASE}/results"
shutil.rmtree(out, ignore_errors=True)
for d in glob.glob(f"{W}/runs/forge/*"):
    dst = f"{out}/{os.path.basename(d)}"
    os.makedirs(dst, exist_ok=True)
    for f in glob.glob(d + "/*"):
        if os.path.isfile(f):
            shutil.copy(f, dst)
shutil.make_archive(f"{BASE}/results", "zip", out)
print(open(glob.glob(f"{out}/*/REPORT.md")[0]).read() if glob.glob(f"{out}/*/REPORT.md") else "no report yet")
if not ON_KAGGLE:
    from google.colab import files
    files.download(f"{BASE}/results.zip")
"""),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                       "colab": {"provenance": []}}, "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks" / "forge_portable.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    return str(out)


if __name__ == "__main__":
    print(build())
