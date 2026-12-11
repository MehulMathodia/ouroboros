"""Child process: generate with vLLM, write results, exit (so the GPU memory is fully released before training).

  python -m ouroboros.forge.vllm_gen job.json      job = {model, prompts, n, temperature, max_tokens, seed, out}
"""
import json
import sys


def main():
    job = json.load(open(sys.argv[1], encoding="utf-8"))
    from vllm import LLM, SamplingParams
    llm = LLM(model=job["model"], dtype="float16", gpu_memory_utilization=job.get("gpu_mem", 0.85),
              max_model_len=job.get("max_model_len", 4096), seed=job["seed"])
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in job["prompts"]]
    greedy = job["temperature"] <= 0
    sp = SamplingParams(n=1 if greedy else job["n"], temperature=0.0 if greedy else job["temperature"],
                        top_p=1.0 if greedy else 0.95, max_tokens=job["max_tokens"], seed=job["seed"])
    outs = llm.generate(texts, sp)
    json.dump([[c.text for c in o.outputs] for o in outs], open(job["out"], "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
