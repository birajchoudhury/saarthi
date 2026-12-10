"""A fake OpenAI-compatible client: replays scripted replies, records every request.

    client = FakeClient(
        reply(tool_calls=[tool_call("get_time", '{"city_timezone": "UTC"}')], finish_reason="tool_calls"),
        reply("It is noon."),
    )
"""

import copy
from types import SimpleNamespace as NS


class FakeMessage(NS):
    """The parts of the SDK's message object the loop uses, including model_dump."""

    def model_dump(self, exclude_none=True):
        d = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in self.tool_calls
            ]
        return {k: v for k, v in d.items() if v is not None} if exclude_none else d


def tool_call(name, arguments, id=None):
    return NS(id=id or f"call_{name}", type="function", function=NS(name=name, arguments=arguments))


def reply(content=None, tool_calls=None, finish_reason="stop", input_tokens=10, output_tokens=5):
    message = FakeMessage(role="assistant", content=content, tool_calls=tool_calls)
    return NS(choices=[NS(index=0, message=message, finish_reason=finish_reason)],
              usage=NS(prompt_tokens=input_tokens, completion_tokens=output_tokens))


class BadRequest(Exception):
    """What a strict provider raises for a history it can't accept (a 400 Bad Request)."""


def provider_would_reject(messages):
    """The provider's own check, written independently of saarthi.core.validator on purpose:
    every tool call must be answered by the tool messages directly after it."""
    for i, m in enumerate(messages):
        for call in m.get("tool_calls") or []:
            following = []
            for later in messages[i + 1:]:
                if later.get("role") != "tool":
                    break
                following.append(later.get("tool_call_id"))
            if call["id"] not in following:
                return f"tool call {call['id']} has no tool message directly after it"
    return None


class FakeClient:
    """Returns the scripted replies in order. With repeat_last=True the last reply repeats
    forever, with fresh tool-call IDs each time, as a real provider would give; otherwise
    running out of script raises, like a provider error would.
    With strict=True it rejects broken histories with BadRequest, like a real provider."""

    def __init__(self, *replies, repeat_last=False, strict=False):
        self.replies = list(replies)
        self.repeat_last = repeat_last
        self.strict = strict
        self.requests = []  # a deep copy of every request's keyword arguments
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        if self.strict and (problem := provider_would_reject(kwargs.get("messages", []))):
            raise BadRequest(f"400 Bad Request: {problem}")
        i = len(self.requests) - 1
        repeat = 0
        if i >= len(self.replies):
            if not (self.repeat_last and self.replies):
                raise RuntimeError("FakeClient: script exhausted")
            repeat, i = i - len(self.replies) + 1, len(self.replies) - 1
        r = self.replies[i]
        if isinstance(r, BaseException):
            raise r
        if repeat:
            r = copy.deepcopy(r)
            for call in r.choices[0].message.tool_calls or []:
                call.id = f"{call.id}_{repeat}"
        return r
