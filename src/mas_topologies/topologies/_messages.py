"""Shared helpers for turning AutoGen messages into loggable dicts (with token usage)."""

from typing import Any, Dict, List, Optional, Sequence

from autogen_agentchat.messages import BaseChatMessage


def message_dict(message: BaseChatMessage, source: Optional[str] = None) -> Dict[str, Any]:
    """``{"source", "content"}`` for one chat message, plus its token usage.

    ``prompt_tokens`` / ``completion_tokens`` are added when the message came
    from a model call (AutoGen's ``models_usage``); CodeRunner output has none.
    """
    d: Dict[str, Any] = {"source": source or message.source, "content": message.to_text()}
    usage = getattr(message, "models_usage", None)
    if usage is not None:
        d["prompt_tokens"] = usage.prompt_tokens
        d["completion_tokens"] = usage.completion_tokens
    return d


TOOL_SUFFIX = " [tool]"


def tool_event_dict(event) -> Optional[Dict[str, Any]]:
    """``{"source": "<agent> [tool]", "content", "kind", usage...}`` for a tool-call event.

    Tool calls are AutoGen *events*, not chat messages, but the model call that requested a
    tool carries token usage that must be counted.  The " [tool]" suffix keeps these entries
    apart from the agent's own messages (final-answer extraction only reads the latter).
    Returns None for other events.
    """
    from autogen_agentchat.messages import ToolCallExecutionEvent, ToolCallRequestEvent

    if isinstance(event, ToolCallRequestEvent):
        calls = "\n".join(f"{c.name}({c.arguments})" for c in event.content)
        d = {"source": event.source + TOOL_SUFFIX, "content": calls, "kind": "tool_call"}
    elif isinstance(event, ToolCallExecutionEvent):
        out = "\n".join(str(r.content) for r in event.content)
        d = {"source": event.source + TOOL_SUFFIX, "content": out, "kind": "tool_result"}
    else:
        return None
    usage = getattr(event, "models_usage", None)
    if usage is not None:
        d["prompt_tokens"] = usage.prompt_tokens
        d["completion_tokens"] = usage.completion_tokens
    return d


def collect_messages(messages: Sequence) -> List[Dict[str, Any]]:
    """Return every agent chat message as ``{"source", "content", ...}`` dicts.

    The initial task message (``source="user"``) is skipped because it is the
    input, not part of the conversation.  Internal events (``BaseAgentEvent``)
    are skipped because their content is repeated in the chat messages, except
    tool-call events (see :func:`tool_event_dict`), whose model calls cost tokens.
    """
    out = []
    for m in messages:
        if isinstance(m, BaseChatMessage):
            if m.source != "user":
                out.append(message_dict(m))
        else:
            d = tool_event_dict(m)
            if d is not None:
                out.append(d)
    return out


def response_messages(response, source: Optional[str] = None) -> List[Dict[str, Any]]:
    """Dicts for an ``on_messages`` Response: its tool-call events, then its chat message."""
    out = []
    for e in getattr(response, "inner_messages", None) or []:
        d = tool_event_dict(e)
        if d is not None:
            if source is not None:
                d["source"] = source + TOOL_SUFFIX
            out.append(d)
    out.append(message_dict(response.chat_message, source=source))
    return out


def summarize_usage(messages: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Token totals of a run: overall and per message source (role).

    Returns ``{"total": {...}, "by_source": {source: {...}}}`` where each entry
    has ``prompt_tokens``, ``completion_tokens`` and ``calls`` (model calls).
    """
    def empty() -> Dict[str, int]:
        return {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}

    total, by_source = empty(), {}
    for m in messages:
        if "prompt_tokens" not in m:
            continue
        for bucket in (total, by_source.setdefault(m["source"], empty())):
            bucket["prompt_tokens"] += m["prompt_tokens"]
            bucket["completion_tokens"] += m["completion_tokens"]
            bucket["calls"] += 1
    return {"total": total, "by_source": by_source}


__all__ = ["message_dict", "collect_messages", "response_messages", "tool_event_dict",
           "summarize_usage", "TOOL_SUFFIX"]
