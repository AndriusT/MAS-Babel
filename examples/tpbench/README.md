# TPBench data for `agreement_cascade.ipynb`

| File | What it is |
|---|---|
| `tpbench_public.json` | The 10 public TPBench problems (with reference answers and implementations). |
| `stored_runs.json` | Stored single-model runs on these problems (Claude Haiku 5.5 ×2, GPT-6 Luna ×2, Claude Sonnet 5.5 ×1): final answer, score, tokens and cost per problem. |
| `paper_reference.json` | The paper's TPBench cascade numbers and each agreement decision, which the notebook checks it reproduces. |
| `tpbench_tools.py`, `tpbench_exec.py` | Scoring and agreement checks for function answers, copied from the MAS-Babel benchmark harness. |

`stored_runs.json` and `paper_reference.json` are written by `analysis/export_cascade_example.py`
in the MAS-Babel benchmark code, from the scored runs used in the paper.

## TPBench licence and citation

The problems in `tpbench_public.json` are the public split of TPBench, from the Hugging Face
dataset [`ZhiqiGao/TPBench`](https://huggingface.co/datasets/ZhiqiGao/TPBench), released under
the MIT licence (see the dataset card). More at <https://tpbench.org>. If you use them, cite:

> D. J. H. Chung, Z. Gao, Y. Kvasiuk, T. Li, M. Münchmeyer, M. Rudolph, F. Sala,
> S. C. Tadepalli, *Theoretical Physics Benchmark (TPBench): a Dataset and Study of AI
> Reasoning Capabilities in Theoretical Physics*, arXiv:2502.15815 (2025).
