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
    With strict=True it rejects broken histories with BadRequest, like a real provider.
    When a request asks for stream=True, each reply is delivered as chunks of `chunk_size`
    characters (see chunks_for), exactly as a streaming provider would send it."""

    def __init__(self, *replies, repeat_last=False, strict=False, chunk_size=3):
        self.replies = list(replies)
        self.repeat_last = repeat_last
        self.strict = strict
        self.chunk_size = chunk_size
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
        if isinstance(r, RawStream):
            return r.stream()
        if isinstance(r, BrokenStream):
            if not kwargs.get("stream"):
                raise r.error or ConnectionError("connection lost")
            return r.chunks(self.chunk_size)
        if kwargs.get("stream"):
            return iter(chunks_for(r, self.chunk_size))
        return r


# ---- streamed responses: chunks shaped like the SDK's ChatCompletionChunk ----

def chunk(content=None, tool_calls=None, finish_reason=None, usage=None, role=None, id="chatcmpl-1", model="fake-model"):
    """One streamed chunk. With usage= and nothing else, it's the final usage-only chunk (no choices)."""
    if usage is not None and content is None and tool_calls is None and finish_reason is None:
        return NS(id=id, model=model, choices=[], usage=NS(prompt_tokens=usage[0], completion_tokens=usage[1]))
    delta = NS(role=role, content=content, tool_calls=tool_calls)
    return NS(id=id, model=model, choices=[NS(index=0, delta=delta, finish_reason=finish_reason)], usage=None)


def call_piece(index, id=None, name=None, arguments=None):
    """One piece of one tool call, as it appears in a chunk's delta.tool_calls."""
    function = NS(name=name, arguments=arguments) if (name is not None or arguments is not None) else None
    return NS(index=index, id=id, type="function" if id else None, function=function)


def chunks_for(response, size=3):
    """Chop a non-streamed fake response into the chunks a stream would deliver: a role chunk,
    the text `size` characters at a time, each tool call (id and name first, then its
    arguments `size` characters at a time), the finish reason, and a usage-only chunk."""
    message, choice = response.choices[0].message, response.choices[0]
    same = {"id": getattr(response, "id", None), "model": getattr(response, "model", None)}   # on every chunk, as servers do
    out = [chunk(role="assistant", **same)]
    text = message.content or ""
    out += [chunk(content=text[i:i + size], **same) for i in range(0, len(text), size)]
    for index, call in enumerate(message.tool_calls or []):
        args = call.function.arguments or ""
        out.append(chunk(tool_calls=[call_piece(index, id=call.id, name=call.function.name, arguments=args[:size])], **same))
        out += [chunk(tool_calls=[call_piece(index, arguments=args[i:i + size])], **same) for i in range(size, len(args), size)]
    out.append(chunk(finish_reason=choice.finish_reason, **same))
    usage = getattr(response, "usage", None)
    if usage is not None:
        out.append(chunk(usage=(usage.prompt_tokens, usage.completion_tokens), **same))
    return out


class BrokenStream:
    """A scripted reply whose stream breaks off: the first `keep` chunks arrive, then `error` is
    raised (a dropped connection), or, with error=None, the stream just ends without a finish
    reason. With keep="all", every chunk arrives (finish reason included) before the error."""

    def __init__(self, response, keep, error=ConnectionResetError("connection reset by peer")):
        self.response, self.keep, self.error = response, keep, error

    def chunks(self, size):
        all_chunks = chunks_for(self.response, size)
        if self.keep == "all":
            kept = [c for c in all_chunks if c.choices]          # everything except the usage chunk
        else:
            kept = [c for c in all_chunks if c.choices and not c.choices[0].finish_reason][:self.keep]
        def gen():
            yield from kept
            if self.error is not None:
                raise self.error
        return gen()


class RawStream:
    """A scripted stream made of exactly these chunks (hand-built with chunk() and call_piece()),
    optionally ending with `error` raised while fetching the next chunk. Records whether the
    loop closed it, as the SDK's stream objects need closing to release the connection."""

    def __init__(self, chunks, error=None):
        self._chunks, self.error, self.closed = list(chunks), error, False

    def stream(self):
        return self

    def __iter__(self):
        self._it = iter(self._chunks)
        return self

    def __next__(self):
        try:
            return next(self._it)
        except StopIteration:
            if self.error is not None:
                error, self.error = self.error, None
                raise error
            raise

    def close(self):
        self.closed = True
