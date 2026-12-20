"""Tests for the agreement cascade (mas_topologies.cascade).  No model calls."""

import json
from unittest.mock import AsyncMock, patch

import pytest

from mas_topologies.agent import TopologyAgent
from mas_topologies.cascade import CascadeAgent
from mas_topologies.models import TopologyResult
from mas_topologies.prompts import PromptSet


class FakeAgent:
    """Stands in for a TopologyAgent: returns a fixed answer and counts calls."""

    def __init__(self, answer, name="Architect", tokens=(10, 5), tool=False):
        self.answer, self.name, self.tokens, self.tool = answer, name, tokens, tool
        self.calls = []
        self.prompts = f"prompts-of-{answer}"

    async def run(self, context, interactive=False, metadata=None):
        self.calls.append(context)
        msgs = [{"source": self.name, "content": f"... FINAL ANSWER: {self.answer}",
                 "prompt_tokens": self.tokens[0], "completion_tokens": self.tokens[1]}]
        if self.tool:
            msgs.insert(0, {"source": self.name + " [tool]", "content": "call",
                            "prompt_tokens": 1, "completion_tokens": 1})
        return TopologyResult(response_text=f"FINAL ANSWER: {self.answer}", messages=msgs,
                              final_answer=self.answer, final_answer_tagged=True)


TASK = "What is 2 + 2?"


class TestConstruction:
    def test_needs_two_members(self):
        with pytest.raises(ValueError):
            CascadeAgent([FakeAgent("4")], FakeAgent("4"))

    def test_prompts_from_first_member(self):
        c = CascadeAgent([FakeAgent("a"), FakeAgent("b")], FakeAgent("s"))
        assert c.prompts == "prompts-of-a"


class TestAgreementRule:
    def _c(self, **kw):
        return CascadeAgent([FakeAgent("x"), FakeAgent("y")], FakeAgent("s"), **kw)

    def test_default_normalizer_ignores_formatting(self):
        c = self._c()
        assert c.agree(["80", "$80.0$"])
        assert c.agree(["\\boxed{8e1}", "80"])
        assert not c.agree(["80", "81"])

    def test_all_members_must_agree(self):
        assert not self._c().agree(["4", "4", "5"])
        assert self._c().agree(["4", "4", "4"])

    def test_empty_answers_never_agree(self):
        c = self._c()
        assert not c.agree(["", ""])
        assert not c.agree([None, None])
        assert not c.agree(["  ", ""])

    def test_custom_normalizer(self):
        c = self._c(answer_normalizer=lambda a: str(round(float(a), 1)))
        assert c.agree(["1.01", "1.04"])
        assert not c.agree(["1.01", "1.2"])

    def test_agree_fn_overrides_normalizer(self):
        seen = []

        def agree_fn(answers):
            seen.append(answers)
            return True

        c = self._c(answer_normalizer=lambda a: a, agree_fn=agree_fn)
        assert c.agree(["anything", "else"])
        assert seen == [["anything", "else"]]


class TestRun:
    async def test_agreement_accepts_and_skips_strong(self):
        a, b, s = FakeAgent("4"), FakeAgent("4.0"), FakeAgent("5")
        r = await CascadeAgent([a, b], s).run(TASK)
        assert r.final_answer == "4"                       # first member's run
        assert r.info == {"member_answers": ["4", "4.0"], "agree": True,
                          "escalated": False, "escalation_answer": None}
        assert a.calls == [TASK] and b.calls == [TASK] and s.calls == []

    async def test_disagreement_escalates(self):
        a, b, s = FakeAgent("4"), FakeAgent("5"), FakeAgent("4")
        r = await CascadeAgent([a, b], s).run(TASK)
        assert r.final_answer == "4" and r.info["escalated"] and not r.info["agree"]
        assert r.info["escalation_answer"] == "4"
        assert s.calls == [TASK]
        assert r.response_text == "FINAL ANSWER: 4"

    async def test_strong_answer_used_even_if_it_matches_no_member(self):
        r = await CascadeAgent([FakeAgent("1"), FakeAgent("2")], FakeAgent("3")).run(TASK)
        assert r.final_answer == "3"

    async def test_empty_member_answers_escalate(self):
        s = FakeAgent("4")
        r = await CascadeAgent([FakeAgent(""), FakeAgent("")], s).run(TASK)
        assert r.info["escalated"] and r.final_answer == "4" and s.calls == [TASK]

    async def test_messages_renamed_and_usage_per_model(self):
        a = FakeAgent("4", tokens=(10, 1), tool=True)
        b = FakeAgent("5", tokens=(20, 2))
        s = FakeAgent("4", name="Judge", tokens=(100, 10))
        r = await CascadeAgent([a, b], s).run(TASK)
        sources = [m["source"] for m in r.messages]
        assert sources == ["Member_1 [tool]", "Member_1", "Member_2", "Escalation"]
        by = r.usage["by_source"]
        assert by["Member_1"]["prompt_tokens"] == 10
        assert by["Member_2"]["prompt_tokens"] == 20
        assert by["Escalation"]["completion_tokens"] == 10
        assert r.usage["total"]["prompt_tokens"] == 10 + 1 + 20 + 100
        # the members' own message lists are not modified
        assert (await a.run(TASK)).messages[1]["source"] == "Architect"

    async def test_nested_cascade(self):
        inner = CascadeAgent([FakeAgent("7"), FakeAgent("8")], FakeAgent("7"))
        outer = CascadeAgent([inner, FakeAgent("7")], FakeAgent("0"))
        r = await outer.run(TASK)
        assert r.final_answer == "7" and not r.info["escalated"]

    async def test_session_log(self, tmp_path):
        c = CascadeAgent([FakeAgent("4"), FakeAgent("5")], FakeAgent("4"),
                         log_dir=str(tmp_path))
        await c.run(TASK, metadata={"problem_id": "p1"})
        (log,) = list(tmp_path.glob("session_cascade_*.jsonl"))
        entry = json.loads(log.read_text().splitlines()[0])
        assert entry["topology"] == "cascade" and entry["problem_id"] == "p1"
        assert entry["info"]["escalated"] is True and entry["final_answer"] == "4"


class TestWithTopologyAgents:
    """End to end through real TopologyAgent objects, with the topology call patched."""

    async def test_two_single_agents(self):
        prompts = PromptSet(system_message="You are a test agent.")
        members = [TopologyAgent(model_client=object(), prompts=prompts) for _ in range(2)]
        strong = TopologyAgent(model_client=object(), prompts=prompts)
        replies = iter([
            TopologyResult(response_text="FINAL ANSWER: 42",
                           messages=[{"source": "Architect", "content": "FINAL ANSWER: 42"}]),
            TopologyResult(response_text="FINAL ANSWER: 42.0",
                           messages=[{"source": "Architect", "content": "FINAL ANSWER: 42.0"}]),
        ])
        with patch("mas_topologies.agent.run_single", new_callable=AsyncMock,
                   side_effect=lambda *a, **k: next(replies)) as m:
            r = await CascadeAgent(members, strong).run(TASK)
        assert m.await_count == 2                          # strong agent never called
        assert r.final_answer == "42" and r.info["agree"]
