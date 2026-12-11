How to choose and make an edit to solver.py:

- Read the failures first. Classify each: wrong function name/signature, wrong logic, edge case missed,
  crash/exception in solve(), timeout, or output that is not plain Python.
- Fix the most common class. One change per edit; keep everything that already works.
- Levers that usually help a coding agent:
  - verification: run the candidate together with the visible tests via tools.run_python
    (definition first, then the asserts) and look at the error
  - repair loop: if the visible tests fail, send the code and the error back to the LLM, ask for a fix,
    re-test, and repeat while tools.budget allows
  - sampling: generate several candidates (different seeds/temperatures) and keep one that passes
  - prompting: insist on the exact function name and argument order from the visible test; ask for edge cases
- solve() must return plain Python code (no markdown fences, no prose) and must never raise:
  wrap the work in try/except and return the best code found so far.
- An edit that does not change the code returned in failing cases cannot raise the score.
