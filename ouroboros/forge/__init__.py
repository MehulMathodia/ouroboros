"""Ouroboros v2 ("forge"): a model that improves its own weights by training on its own verified solutions.

Loop (expert iteration / STaR / ReST-EM): sample k solutions per practice problem -> run them against the tests in
a sandbox -> keep only correct ones -> LoRA-fine-tune the base model on them -> examine on held-out problems ->
repeat with the improved model. See docs/LEARNING_GUIDE.md and docs/V2_FORGE.md.
"""
