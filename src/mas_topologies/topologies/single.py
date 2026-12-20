"""Single-agent topology: one LLM call, returns response text."""

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console

from ..models import TopologyResult
from ._executor import DoneTermination, make_code_executor_agent, tool_kwargs
from ._messages import collect_messages, message_dict, response_messages


async def run(
    context: str,
    model_client,
    system_message: str,
    interactive: bool = False,
    execute_code: bool = False,
    work_dir: str = "code_workspace",
    tools=None,
    max_tool_iterations: int = 5,
) -> TopologyResult:
    """Single agent, one shot (or interactive console mode).

    When *execute_code* is ``True`` a :class:`CodeExecutorAgent` is added to the
    group chat so the agent can write and run Python code, see the output, and
    refine its answer.  The conversation terminates when the agent says ``DONE``
    (after running any code in that same message) or after 10 messages.

    When *execute_code* is ``False`` (default) the existing fast single-call
    path is used unchanged.

    *tools* (e.g. ``[python_code_tool(work_dir)]``) are given to the agent, which can
    call them mid-turn and then finishes its answer (``reflect_on_tool_use``); tool
    calls are recorded as ``"Architect [tool]"`` messages with their token usage.
    """
    agent = AssistantAgent(
        name="Architect",
        model_client=model_client,
        system_message=system_message,
        **tool_kwargs(tools, max_tool_iterations),
    )

    if execute_code:
        agents = [agent, make_code_executor_agent(work_dir, sources=["Architect"])]
        termination = DoneTermination("Architect") | MaxMessageTermination(10)
        team = RoundRobinGroupChat(agents, termination_condition=termination)
        if interactive:
            result = await Console(team.run_stream(task=context))
        else:
            result = await team.run(task=context)
        arch_msgs = [m for m in result.messages if m.source == "Architect" and isinstance(m, TextMessage)]
        text = arch_msgs[-1].content if arch_msgs else result.messages[-1].to_text()
        messages = collect_messages(result.messages)
        rounds_used = len(arch_msgs)
    elif interactive:
        termination = TextMentionTermination("APPROVED")
        team = RoundRobinGroupChat([agent], termination_condition=termination)
        result = await Console(team.run_stream(task=context))
        arch_msgs = [m for m in result.messages if m.source == "Architect"]
        text = arch_msgs[-1].content if arch_msgs else result.messages[-1].content
        messages = [message_dict(arch_msgs[-1])] if arch_msgs else [{"source": "Architect", "content": text}]
        rounds_used = 1
    else:
        response = await agent.on_messages(
            [TextMessage(content=context, source="user")],
            cancellation_token=None,
        )
        text = response.chat_message.content
        print(text)
        messages = response_messages(response)
        rounds_used = 1

    return TopologyResult(
        response_text=text,
        messages=messages,
        rounds_used=rounds_used,
    )
