"""One model reply, in our own shape.

The loop reads only this type, never a provider SDK's objects. A reply can come from a
non-streamed response (`reply_from_response`) or, from Day 4 step 2, be assembled from a stream.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str          # JSON text, exactly as the model wrote it (parsed later, by the loop)


@dataclass(frozen=True)
class Reply:
    text: str | None
    tool_calls: tuple[ToolCall, ...]
    finish_reason: str | None
    input_tokens: int | None = None
    output_tokens: int | None = None
    response_id: str | None = None
    model: str | None = None
    incomplete: str | None = None   # why a streamed reply never finished; None when it did

    def malformed(self):
        """What makes this reply's tool calls unusable, or None: a call with no id or no name, or
        two calls sharing an id. Such calls can't be run safely, and their results couldn't be
        matched to them in the transcript (the validator would then reject every later prompt)."""
        seen = set()
        for k, call in enumerate(self.tool_calls, start=1):
            if not call.id:
                return f"tool call {k} has no id"
            if not call.name:
                return f"tool call {call.id} has no name"
            if call.id in seen:
                return f"tool call id {call.id} appears twice in one reply"
            seen.add(call.id)
        return None

    def message(self):
        """The reply as an OpenAI-compatible assistant message, for the transcript (ADR-014)."""
        message = {"role": "assistant"}
        if self.text is not None:
            message["content"] = self.text
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        return message


def reply_from_response(response):
    """A non-streamed chat-completions response (from the SDK, or a test fake) → a Reply."""
    choice = response.choices[0]
    message = choice.message
    usage = getattr(response, "usage", None)
    return Reply(
        text=message.content,
        tool_calls=tuple(ToolCall(c.id, c.function.name, c.function.arguments)
                         for c in (message.tool_calls or [])),
        finish_reason=choice.finish_reason,
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        response_id=getattr(response, "id", None),
        model=getattr(response, "model", None),
    )


class ReplyAssembler:
    """Rebuild one Reply from the chunks of a streamed response. Pure: no I/O.

        assembler = ReplyAssembler()
        for chunk in stream:
            text = assembler.feed(chunk)      # the new text in this chunk, or None
        reply = assembler.reply()

    How a stream delivers a reply:
      - text arrives in pieces (`delta.content`);
      - each tool call arrives in pieces too, matched by its `index`: the first piece carries
        the `id` and `name`, later pieces carry a few characters of `arguments` each;
      - `finish_reason` arrives on the last chunk;
      - token usage (when requested) arrives in a final chunk with no choices at all.
    """

    def __init__(self):
        self._text = []
        self._calls = []          # [{"index", "id", "name", "arguments": [pieces]}], in arrival order
        self._current = {}        # index → position in _calls of the call now being built there
        self.finish_reason = None
        self.chunks = 0
        self._usage = (None, None)
        self._id = None
        self._model = None

    def feed(self, chunk):
        self.chunks += 1
        self._id = self._id or getattr(chunk, "id", None)
        self._model = self._model or getattr(chunk, "model", None)
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            self._usage = (getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None))
        new_text = None
        for choice in getattr(chunk, "choices", None) or []:
            if getattr(choice, "index", 0) != 0:      # we only ever ask for one reply (n=1)
                continue
            delta = choice.delta
            if getattr(delta, "content", None):
                self._text.append(delta.content)
                new_text = (new_text or "") + delta.content
            for piece in getattr(delta, "tool_calls", None) or []:
                piece_id = getattr(piece, "id", None)
                index = getattr(piece, "index", None)       # some servers leave it out
                position = self._current.get(index)
                if position is None or (piece_id and self._calls[position]["id"] not in (None, piece_id)):
                    # A new call: the first piece at this index, or a different id at an index in use
                    # (some servers send each parallel call whole, all with index 0).
                    self._calls.append({"index": index, "id": None, "name": None, "arguments": []})
                    position = self._current[index] = len(self._calls) - 1
                call = self._calls[position]
                if piece_id:
                    call["id"] = piece_id
                function = getattr(piece, "function", None)
                if function is not None:
                    if getattr(function, "name", None) and not call["name"]:
                        call["name"] = function.name    # sent once; some servers repeat it, so keep the first
                    if getattr(function, "arguments", None):
                        call["arguments"].append(function.arguments)
            if getattr(choice, "finish_reason", None):
                self.finish_reason = choice.finish_reason
        return new_text

    @property
    def has_content(self):
        """Has any part of the reply itself (text or a tool call) arrived yet?"""
        return bool(self._text or self._calls)

    def reply(self):
        """The Reply so far. Tool calls come back in index order (then arrival order), pieces joined."""
        def order(pair):          # by index (a missing one counts as 0), then by arrival
            position, call = pair
            return (call["index"] if isinstance(call["index"], int) else 0, position)
        ordered = sorted(enumerate(self._calls), key=order)
        calls = tuple(ToolCall(c["id"], c["name"], "".join(c["arguments"])) for _, c in ordered)
        return Reply(
            text="".join(self._text) if self._text else None,
            tool_calls=calls,
            finish_reason=self.finish_reason,
            input_tokens=self._usage[0],
            output_tokens=self._usage[1],
            response_id=self._id,
            model=self._model,
        )
