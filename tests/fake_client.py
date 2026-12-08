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


class FakeClient:
    """Returns the scripted replies in order. With repeat_last=True the last reply repeats
    forever; otherwise running out of script raises, like a provider error would."""

    def __init__(self, *replies, repeat_last=False):
        self.replies = list(replies)
        self.repeat_last = repeat_last
        self.requests = []  # a deep copy of every request's keyword arguments
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        i = len(self.requests) - 1
        if i >= len(self.replies):
            if not (self.repeat_last and self.replies):
                raise RuntimeError("FakeClient: script exhausted")
            i = len(self.replies) - 1
        r = self.replies[i]
        if isinstance(r, Exception):
            raise r
        return r
