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
