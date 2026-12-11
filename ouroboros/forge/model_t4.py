"""Model backend for Kaggle T4 GPUs (swapped in by kaggle_exp.py; the local backend is model.py).

Differences from model.py, and why:
  - T4 (compute capability 7.5) has no bf16 support, so weights are fp16; LoRA weights stay fp32 and training uses
    autocast + a GradScaler (loss scaling prevents fp16 gradients from underflowing to zero).
  - Sampling uses vLLM (several times faster than HF generate) in a child process, so its GPU memory is released
    before training. LoRA adapters are merged into a copy of the base model on the CPU, so vLLM can load them.
Function signatures match model.py so the loop code is unchanged.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

DTYPE = torch.float16
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _from_pretrained(cls, model_id, **kw):
    try:
        return cls.from_pretrained(model_id, dtype=DTYPE, **kw)
    except TypeError:
        return cls.from_pretrained(model_id, torch_dtype=DTYPE, **kw)


def _merged(model_id: str, adapter: str | None) -> str:
    """Merge the LoRA adapter into a full model vLLM can load. Written to LOCAL scratch, not next to the adapter:
    on Colab runs/ is a symlink to Google Drive, and a merged 1.5B fp16 model is ~3 GB (4 per run would fill a
    free 15 GB Drive). A merge takes about a minute, so redoing it after a disconnect is cheap."""
    if not adapter:
        return model_id
    a = Path(adapter)
    weights = next(a.glob("adapter_model.*"), a / "adapter_config.json")
    st = weights.stat()
    key = f"{a.parent.parent.name}_{a.name}_{st.st_size}_{int(st.st_mtime)}"   # changes if the adapter is retrained
    out = Path(os.environ.get("FORGE_SCRATCH", tempfile.gettempdir())) / "forge_merged" / key
    if (out / "config.json").exists():
        return str(out)
    for old in out.parent.glob(f"{a.parent.parent.name}_*"):     # only one merged model per run is ever needed
        shutil.rmtree(old, ignore_errors=True)
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = _from_pretrained(AutoModelForCausalLM, model_id)          # CPU merge: no GPU memory needed
    PeftModel.from_pretrained(base, adapter).merge_and_unload().save_pretrained(str(out))
    AutoTokenizer.from_pretrained(model_id).save_pretrained(str(out))
    return str(out)


def load(model_id: str, adapter: str | None = None):
    """Returns a lightweight handle; vLLM loads the weights inside its own process."""
    return {"model_dir": _merged(model_id, adapter)}, None


def _free_gpu_fraction() -> float:
    """Free GPU memory / total, after this process returns its cached blocks to the driver.

    vLLM refuses to start if free memory is below gpu_memory_utilization x total. After train_lora this process
    still holds a CUDA context and PyTorch's cached blocks, which a child process sees as used memory."""
    gc.collect()
    if not torch.cuda.is_initialized():
        return 1.0                                   # this process has never touched the GPU
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    return free / total


def sample(model, tok, prompts: list[str], n: int = 1, temperature: float = 0.0, max_new_tokens: int = 512,
           batch_size: int = 0, seed: int = 0, log=print) -> list[list[str]]:
    d = Path(tempfile.mkdtemp(prefix="vllm_"))
    gpu_mem = min(0.85, _free_gpu_fraction() - 0.05)
    if gpu_mem < 0.3:
        raise RuntimeError(f"only {gpu_mem + 0.05:.0%} of GPU memory is free; vLLM needs more")
    job = {"model": model["model_dir"], "prompts": prompts, "n": n, "temperature": temperature,
           "max_tokens": max_new_tokens, "seed": seed, "out": str(d / "out.json"), "gpu_mem": round(gpu_mem, 3)}
    (d / "job.json").write_text(json.dumps(job), encoding="utf-8")
    t0 = time.time()
    p = subprocess.run([sys.executable, "-m", "ouroboros.forge.vllm_gen", str(d / "job.json")],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("vLLM generation failed:\n" + (p.stderr or p.stdout)[-3000:])
    outs = json.loads((d / "out.json").read_text(encoding="utf-8"))
    log(f"    vLLM: {sum(len(o) for o in outs)} samples in {time.time() - t0:.0f}s")
    return outs


def train_lora(model_id: str, pairs: list[tuple[str, str]], out_dir: Path, epochs: int = 2, lr: float = 2e-4,
               r: int = 16, alpha: int = 32, batch_size: int = 4, grad_accum: int = 4, max_len: int = 1024,
               seed: int = 0, log=print) -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    random.seed(seed)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = _from_pretrained(AutoModelForCausalLM, model_id).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, target_modules=LORA_TARGETS,
                                             task_type="CAUSAL_LM"))
    for p in model.parameters():                     # trainable LoRA weights in fp32 (stable optimizer updates)
        if p.requires_grad:
            p.data = p.data.float()
    chat = lambda u: tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
    data = []
    for user, resp in pairs:
        p_ids = tok(chat(user), add_special_tokens=False)["input_ids"]
        r_ids = tok(resp + tok.eos_token, add_special_tokens=False)["input_ids"]
        data.append(((p_ids + r_ids)[:max_len], ([-100] * len(p_ids) + r_ids)[:max_len]))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = math.ceil(len(data) / (batch_size * grad_accum)) * epochs
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    t0, step, losses = time.time(), 0, []
    for ep in range(epochs):
        random.shuffle(data)
        for b in range(0, len(data), batch_size):
            chunk = data[b:b + batch_size]
            L = max(len(x[0]) for x in chunk)
            ids = torch.full((len(chunk), L), tok.pad_token_id)
            lab = torch.full((len(chunk), L), -100)
            att = torch.zeros((len(chunk), L), dtype=torch.long)
            for i, (x, y) in enumerate(chunk):
                ids[i, :len(x)], lab[i, :len(y)], att[i, :len(x)] = torch.tensor(x), torch.tensor(y), 1
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss / grad_accum
            scaler.scale(loss).backward()
            losses.append(loss.item() * grad_accum)
            if (b // batch_size + 1) % grad_accum == 0 or b + batch_size >= len(data):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0:
                    log(f"    train step {step}/{steps} loss {sum(losses[-40:]) / len(losses[-40:]):.4f} ({time.time() - t0:.0f}s)")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    del model, opt, sched, params
    gc.collect()                                     # PEFT/transformers objects can sit in reference cycles
    torch.cuda.empty_cache()
    return {"examples": len(data), "steps": step, "final_loss": round(sum(losses[-40:]) / max(1, len(losses[-40:])), 4),
            "seconds": round(time.time() - t0)}
