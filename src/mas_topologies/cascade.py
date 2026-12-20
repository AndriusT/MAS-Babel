"""Agreement cascade: answer cheaply when independent agents agree, escalate otherwise.

An *agreement cascade* (an LLM cascade that escalates on disagreement) is not a new
topology: it composes complete :class:`~mas_topologies.agent.TopologyAgent` runs.

1. The *members* (two or more agents, usually inexpensive models) answer the task
   independently and in parallel.
2. If all their final answers agree, that answer is returned (the first member's run).
3. Otherwise the *strong* agent (usually a stronger, more expensive model) answers the
   task, and its answer is returned.

Disagreement between independent answers is a training-free signal that a problem is
hard; agreement between *different* models is a good signal that the answer is right,
because different models rarely make the same mistake.  Members may also be the same
model sampled twice (a "self-agreement" cascade), which is cheaper but weaker: a model
tends to repeat its own errors.

Any agent with an async ``run(context) -> TopologyResult`` method can be a member or the
strong agent, so members can themselves be multi-agent topologies and cascades can be
nested.

Related work: FrugalGPT (Chen et al. 2023) for LLM cascades; Yue et al. (ICLR 2024) for
consistency-based escalation.

Usage::

    from mas_topologies import TopologyAgent
    from mas_topologies.cascade import CascadeAgent

    cascade = CascadeAgent(
        members=[TopologyAgent(model_client=cheap_a), TopologyAgent(model_client=cheap_b)],
        strong=TopologyAgent(model_client=strong_client),
    )
    result = await cascade.run(task)
    result.final_answer, result.info["escalated"]

Messages are renamed so per-role token usage is attributed to each model: member *i* ->
``"Member_<i>"``, strong agent -> ``"Escalation"`` (tool calls keep the ``" [tool]"`` suffix).
"""

import asyncio
import json
import os
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence

from .models import TopologyResult
from .protocol import normalize_answer
from .topologies._messages import TOOL_SUFFIX, summarize_usage


def _rename(messages: Sequence[Dict[str, Any]], name: str) -> List[Dict[str, Any]]:
    """Copy *messages* with their source set to *name* (tool calls keep their suffix)."""
    out = []
    for m in messages:
        src = m.get("source", "")
        new = name + TOOL_SUFFIX if src.endswith(TOOL_SUFFIX) else name
        out.append({**m, "source": new})
    return out


class CascadeAgent:
    """Run *members* in parallel; accept their answer if they agree, else ask *strong*.

    Args:
        members: Two or more agents with an async ``run(context)`` returning a
            :class:`TopologyResult` (normally :class:`TopologyAgent` instances).
        strong: The agent asked when the members disagree.
        answer_normalizer: Maps an extracted final answer to a key; members agree when
            all keys are equal.  Default :func:`~mas_topologies.protocol.normalize_answer`
            (formatting removed, numbers compared at 6 significant digits).  Pass your own
            for e.g. a numeric tolerance or symbolic equivalence.
        agree_fn: Optional full replacement of the agreement rule: called with the list of
            member answers, returns ``True`` to accept.  Use it when agreement is not a key
            comparison (e.g. answers are code compared by running it).  Overrides
            *answer_normalizer*.
        log_dir: Optional directory for a JSONL session log (one line per run).

    Empty answers never agree: if every member returns an empty answer, the task is
    escalated.

    ``run`` returns a :class:`TopologyResult` whose ``info`` holds
    ``member_answers``, ``agree``, ``escalated`` and ``escalation_answer``.
    """

    def __init__(
        self,
        members: Sequence[Any],
        strong: Any,
        answer_normalizer: Callable[[str], str] = normalize_answer,
        agree_fn: Optional[Callable[[List[str]], bool]] = None,
        log_dir: Optional[str] = None,
    ):
        if len(members) < 2:
            raise ValueError("a cascade needs at least 2 members")
        self.members = list(members)
        self.strong = strong
        self.answer_normalizer = answer_normalizer
        self.agree_fn = agree_fn
        self._log_path = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self._log_path = os.path.join(log_dir, f"session_cascade_{ts}.jsonl")

    @property
    def prompts(self):
        """The first member's prompt set (if it has one), for code that reads ``agent.prompts``."""
        return getattr(self.members[0], "prompts", None)

    def agree(self, answers: List[str]) -> bool:
        """``True`` when the member *answers* agree (and are not all empty)."""
        if not any((a or "").strip() for a in answers):
            return False
        if self.agree_fn is not None:
            return bool(self.agree_fn(list(answers)))
        keys = [self.answer_normalizer(a or "") for a in answers]
        return all(k == keys[0] for k in keys[1:])

    async def run(
        self,
        context: str,
        interactive: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TopologyResult:
        """Run the cascade on *context*.

        *interactive* is accepted for signature compatibility with
        :meth:`TopologyAgent.run` and ignored (members always run non-interactively).
        """
        results = await asyncio.gather(*(m.run(context) for m in self.members))
        answers = [r.final_answer for r in results]
        messages: List[Dict[str, Any]] = []
        for i, r in enumerate(results, 1):
            messages += _rename(r.messages, f"Member_{i}")

        agree = self.agree(answers)
        chosen, strong_answer = results[0], None
        if not agree:
            strong = await self.strong.run(context)
            messages += _rename(strong.messages, "Escalation")
            chosen, strong_answer = strong, strong.final_answer

        result = TopologyResult(
            response_text=chosen.response_text,
            messages=messages,
            rounds_used=1,
            final_answer=chosen.final_answer,
            final_answer_tagged=chosen.final_answer_tagged,
            usage=summarize_usage(messages),
            info={"member_answers": answers, "agree": agree, "escalated": not agree,
                  "escalation_answer": strong_answer},
        )
        if self._log_path:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"timestamp": datetime.now().isoformat(),
                                    "topology": "cascade", **(metadata or {}),
                                    "final_answer": result.final_answer,
                                    "info": result.info, "usage": result.usage,
                                    "messages": messages}, ensure_ascii=False) + "\n")
        return result


__all__ = ["CascadeAgent"]
