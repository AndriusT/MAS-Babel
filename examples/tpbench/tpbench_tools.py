"""TPBench helpers for examples/agreement_cascade.ipynb.

TPBench answers are Python functions.  An answer is scored by running it against the
reference implementation on 20 random inputs (relative tolerance 1e-5); two answers *agree*
when the same comparison, with one answer as the reference, passes.

Copied from the MAS-Babel benchmark harness (scoring: harness/scoring.py; prompts and task
text: harness/benchmarks.py; tpbench_exec.py is an identical copy) so that this example
reproduces the paper's TPBench numbers exactly.  The benchmark test
tests/test_cascade_equivalence.py checks that the copies match the harness.

Safety: this runs model-written code.  It runs in a separate Python process with a timeout,
memory and CPU limits (Linux / macOS) and a temporary working directory, but it is NOT a
security sandbox: only run code you are willing to run on your own machine.
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
EXEC_SCRIPT = HERE / "tpbench_exec.py"
_LATEX_PY = re.compile(r"\\begin\{python\}\s*(.*?)\s*\\end\{python\}", re.DOTALL)
_DEF = re.compile(r"^\s*def\s+(\w+)\s*\(", re.MULTILINE)

# The settings used for every TPBench score in the paper
TPBENCH_SETTINGS = dict(n_points=20, lo=0.1, hi=10.0, array_len=16, rtol=1e-5, atol=1e-12, seed=0)


def load_problems(path: Path = HERE / "tpbench_public.json") -> Dict[str, dict]:
    """The 10 public TPBench problems, keyed by problem_id."""
    return {r["problem_id"]: r for r in json.loads(Path(path).read_text())}


TPBENCH_SYSTEM_MESSAGE = (
    "You are an expert theoretical physicist. Derive the result from first principles: "
    "state your assumptions, check dimensions and limiting cases, and verify the final "
    "expression. Keep your reasoning concise."
)
TPBENCH_FINAL_ANSWER_HINT = (
    "After your derivation, write the line 'FINAL ANSWER:' on its own line, followed by the "
    "final result as a LaTeX expression and then ONE Python code block implementing the "
    "required function exactly as specified (standard library, numpy or scipy only)."
)
TPBENCH_REMINDER = (
    "Format reminder: the solution must end with the line 'FINAL ANSWER:', followed by the final "
    "LaTeX expression and ONE Python code block implementing the required function "
    "(do not use \\boxed{})."
)
FENCE = chr(96) * 3


def task_text(problem: dict) -> str:
    """The task sent to each model: problem, answer requirements, format reminder."""
    req = _LATEX_PY.sub(lambda m: f"{FENCE}python\n{m.group(1)}\n{FENCE}",
                        problem["code_answer_requirements"]).replace(r"\texttt{python}", "Python")
    return f"Problem:\n{problem['problem']}\n\nAnswer requirements:\n{req}\n\n{TPBENCH_REMINDER}"


def function_name(problem: dict) -> str:
    """Name of the function the answer must define (last def in the code requirements)."""
    names = _DEF.findall(problem["code_answer_requirements"])
    if not names:
        raise ValueError(f"no function in code requirements of {problem['problem_id']}")
    return names[-1]


def reference_code(problem: dict) -> str:
    m = _LATEX_PY.search(problem["reference_implementation"])
    return m.group(1) if m else problem["reference_implementation"]


def code_blocks(text: str) -> List[tuple]:
    """(language, code) for each fenced block, pairing fences line by line."""
    blocks, lang, buf = [], None, []
    for line in text.splitlines():
        s = line.strip()
        if lang is None:
            if s.startswith("```"):
                lang, buf = s[3:].strip().lower(), []
        elif s.startswith("```"):
            blocks.append((lang, "\n".join(buf) + "\n"))
            lang = None
        else:
            buf.append(line)
    return blocks


def extract_code(answer: str, func: str) -> Optional[str]:
    """Last Python code block in *answer* that defines *func* (None if there is none)."""
    blocks = [code for lang, code in code_blocks(answer or "")
              if lang in ("python", "py", "python3", "")
              and re.search(rf"def\s+{re.escape(func)}\s*\(", code)]
    return blocks[-1] if blocks else None


def _limits():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024 ** 3, 2 * 1024 ** 3))     # 2 GB memory
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))                         # 60 s CPU


def compare_functions(ref_code: str, cand_code: str, func: str, timeout_s: float = 90) -> Dict:
    """Run both functions on the same random inputs in a child process; status 'correct' = equal."""
    job = dict(TPBENCH_SETTINGS, ref=ref_code, cand=cand_code, func=func)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run([sys.executable, "-E", str(EXEC_SCRIPT)], input=json.dumps(job),
                                  capture_output=True, text=True, timeout=timeout_s, cwd=tmp,
                                  preexec_fn=_limits if sys.platform != "win32" else None)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "n_points": 0, "max_rel_err": None, "detail": ""}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"status": "crash", "n_points": 0, "max_rel_err": None,
                "detail": (proc.stderr or "")[-300:]}


def score(answer: str, problem: dict) -> bool:
    """True if *answer* contains the required function and it matches the reference."""
    func = function_name(problem)
    code = extract_code(answer, func)
    if code is None:
        return False
    return compare_functions(reference_code(problem), code, func)["status"] == "correct"


def functions_agree(a: str, b: str, problem: dict) -> bool:
    """True if answers *a* and *b* define the required function and give the same outputs."""
    func = function_name(problem)
    ca, cb = extract_code(a, func), extract_code(b, func)
    if ca is None or cb is None:
        return False
    return compare_functions(ca, cb, func)["status"] == "correct"
