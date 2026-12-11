"""Generation-0 solver: a single LLM call, no verification, no retries.

Deliberately minimal. Everything better than this has to be discovered by evolution.
"""
import re

FENCE = "`" * 3
SYSTEM = "You are an expert Python programmer. Write correct, self-contained Python code."
CODE_BLOCK = re.compile(r"^" + FENCE + r"[ \t]*(?:python|py)?[ \t]*\n(.*?)^[ \t]*" + FENCE + r"[ \t]*$", re.S | re.M)


def extract_code(text):
    blocks = CODE_BLOCK.findall(text)
    if blocks:
        return max(blocks, key=len).strip()
    return text.replace(FENCE + "python", "").replace(FENCE, "").strip()


def solve(task, tools):
    tests = "\n".join(task["visible_tests"])
    user = (
        f"{task['prompt']}\n\n"
        f"Your code must pass this test:\n{tests}\n\n"
        "Return only the function (plus any imports it needs) in a single python code block."
    )
    reply = tools.llm(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        temperature=0.2,
        max_tokens=1024,
    )
    return extract_code(reply)
