"""Child process for TPBench scoring: compare a candidate function with the reference.

Run as ``python -E tpbench_exec.py`` with a JSON job on stdin; prints one JSON result.
It executes model-written code, so the parent runs it in a separate process with a
timeout, memory/CPU limits and a temporary working directory (see scoring.py).

Inputs: every parameter gets random positive values, log-uniform in [lo, hi]; parameters
annotated as arrays get a sorted array.  Points where the reference is not finite (or
raises, e.g. outside a physical domain like s > 4 m^2) are redrawn.
"""

import inspect
import json
import math
import sys
import warnings

import numpy as np

PRELUDE = "from typing import *\nimport math\nimport numpy as np\n"


def load(code, func):
    ns = {}
    exec(compile(PRELUDE + code, "<code>", "exec"), ns)
    f = ns.get(func)
    if not callable(f):
        raise NameError(f"function {func!r} not defined")
    return f


def as_array(x):
    if isinstance(x, (tuple, list)):
        x = [np.asarray(v) for v in x]
        return np.concatenate([v.ravel() for v in x])
    return np.asarray(x).ravel()


def finite(x):
    try:
        a = as_array(x).astype(complex)
        return a.size > 0 and bool(np.all(np.isfinite(a)))
    except Exception:
        return False


def draw(sig, rng, lo, hi, array_len):
    args = {}
    for name, p in sig.parameters.items():
        ann = str(p.annotation)
        if "ndarray" in ann or "array" in ann.lower():
            args[name] = np.sort(10 ** rng.uniform(math.log10(lo), math.log10(hi), array_len))
        else:
            args[name] = float(10 ** rng.uniform(math.log10(lo), math.log10(hi)))
    return args


def main():
    job = json.load(sys.stdin)
    out = {"status": None, "n_points": 0, "max_rel_err": None, "detail": ""}
    warnings.simplefilter("ignore")
    try:
        f_ref = load(job["ref"], job["func"])
    except Exception as e:
        out.update(status="ref_error", detail=repr(e)[:300])
        return out
    try:
        f_cand = load(job["cand"], job["func"])
    except Exception as e:
        out.update(status="cand_error", detail=f"load: {e!r}"[:300])
        return out

    sig = inspect.signature(f_ref)
    rng = np.random.default_rng(job.get("seed", 0))
    n = job.get("n_points", 20) if sig.parameters else 1
    points, tries = [], 0
    while len(points) < n and tries < 2000:
        tries += 1
        args = draw(sig, rng, job.get("lo", 0.1), job.get("hi", 10.0), job.get("array_len", 16))
        try:
            ref = f_ref(**{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in args.items()})
        except Exception:
            continue
        if finite(ref):
            points.append((args, ref))
    if not points:
        out.update(status="no_valid_inputs")
        return out

    rtol, atol = job.get("rtol", 1e-5), job.get("atol", 1e-12)
    worst = 0.0
    for args, ref in points:
        try:
            # positional call too: a model may rename parameters
            cand = f_cand(*[(v.copy() if isinstance(v, np.ndarray) else v) for v in args.values()])
            r, c = as_array(ref).astype(complex), as_array(cand).astype(complex)
        except Exception as e:
            out.update(status="cand_error", n_points=len(points), detail=f"call: {e!r}"[:300])
            return out
        if r.shape != c.shape:
            out.update(status="wrong", n_points=len(points), detail=f"shape {c.shape} != {r.shape}")
            return out
        rel = np.abs(c - r) / np.maximum(np.abs(r), atol)
        worst = max(worst, float(np.nanmax(rel)) if np.all(np.isfinite(c)) else math.inf)
    ok = worst <= rtol
    out.update(status="correct" if ok else "wrong", n_points=len(points),
               max_rel_err=None if math.isinf(worst) else worst)
    return out


if __name__ == "__main__":
    print(json.dumps(main()))
