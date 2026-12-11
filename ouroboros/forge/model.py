"""Model side of v2: load a small causal LM (+ optional LoRA adapter), sample solutions in batches, and train a
LoRA adapter on (prompt, response) pairs with the loss on the response tokens only. Runs in .forge-venv.
"""
from __future__ import annotations

import math
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPE = torch.bfloat16
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load(model_id: str, adapter: str | None = None):
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=DTYPE, device_map="cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    return model, tok


def chat_prompt(tok, user: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def sample(model, tok, prompts: list[str], n: int = 1, temperature: float = 0.0, max_new_tokens: int = 512,
           batch_size: int = 32, seed: int = 0, log=print) -> list[list[str]]:
    """Returns n completions per prompt. temperature=0 -> greedy (deterministic exam answers)."""
    torch.manual_seed(seed)
    texts = [chat_prompt(tok, p) for p in prompts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # similar lengths per batch = less padding
    per_batch = max(1, batch_size // n)          # prompts per batch; each expands to n sequences sharing one prefill
    out: list[list[str]] = [[] for _ in prompts]
    t0, done, total = time.time(), 0, len(texts) * n
    for bi, b in enumerate(range(0, len(order), per_batch)):
        idx = order[b:b + per_batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, num_return_sequences=n)
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            kw.update(do_sample=False)
        gen = model.generate(**enc, **kw)              # rows: prompt0 x n, prompt1 x n, ...
        new = gen[:, enc["input_ids"].shape[1]:]
        for j, g in enumerate(new):
            out[idx[j // n]].append(tok.decode(g, skip_special_tokens=True))
        done += len(idx) * n
        if bi % 10 == 0:
            log(f"    sampled {done}/{total} ({time.time() - t0:.0f}s)")
    return out


def train_lora(model_id: str, pairs: list[tuple[str, str]], out_dir: Path, epochs: int = 2, lr: float = 2e-4,
               r: int = 16, alpha: int = 32, batch_size: int = 4, grad_accum: int = 4, max_len: int = 1024,
               seed: int = 0, log=print) -> dict:
    """LoRA SFT from the BASE model on (user prompt, assistant response) pairs. Loss only on response tokens."""
    from peft import LoraConfig, get_peft_model
    random.seed(seed)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=DTYPE, device_map="cuda")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, target_modules=LORA_TARGETS,
                                             task_type="CAUSAL_LM"))
    # tokenize: prompt part masked with -100 so the model learns to produce the response, not the question
    data = []
    for user, resp in pairs:
        p_ids = tok(chat_prompt(tok, user), add_special_tokens=False)["input_ids"]
        r_ids = tok(resp + tok.eos_token, add_special_tokens=False)["input_ids"]   # eos = <|im_end|> for Qwen
        ids = (p_ids + r_ids)[:max_len]
        labels = ([-100] * len(p_ids) + r_ids)[:max_len]
        data.append((ids, labels))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = math.ceil(len(data) / (batch_size * grad_accum)) * epochs
    warm = max(1, int(0.05 * steps))
    def lr_factor(s: int) -> float:          # linear warmup, then linear decay to 0
        return (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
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
            loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss / grad_accum
            loss.backward()
            losses.append(loss.item() * grad_accum)
            if (b // batch_size + 1) % grad_accum == 0 or b + batch_size >= len(data):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0:
                    log(f"    train step {step}/{steps} loss {sum(losses[-40:]) / len(losses[-40:]):.4f} ({time.time() - t0:.0f}s)")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    del model, opt
    torch.cuda.empty_cache()
    return {"examples": len(data), "steps": step, "final_loss": round(sum(losses[-40:]) / max(1, len(losses[-40:])), 4),
            "seconds": round(time.time() - t0)}
