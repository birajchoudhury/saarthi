"""The agent loop: the model picks tools, the harness runs them, until the model answers."""

import json


def execute(tools, request):
    tool = tools[request["name"]]
    return tool(**request["arguments"])


def run(prompt, *, client, model, tools, tool_specs, max_turns=5):
    """Run one prompt to a final answer.

    client      an OpenAI-compatible client (anything with chat.completions.create)
    tools       name -> Python function the harness is allowed to run
    tool_specs  what the model sees: a description of each tool it may ask for
    """
    messages = [{"role": "user", "content": prompt}]

    for _ in range(max_turns):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tool_specs,
        )
        message = response.choices[0].message

        # No tool requested: this is the final answer.
        if not message.tool_calls:
            return message.content

        # Keep the model's tool request in the conversation history.
        messages.append(message.model_dump(exclude_none=True))

        for call in message.tool_calls:
            request = {
                "name": call.function.name,
                "arguments": json.loads(call.function.arguments),
            }
            print("[model requested]", request)
            try:
                result = execute(tools, request)
            except Exception as e:
                result = f"Error: {e}"
            print("[tool result]", result)

            # Hand the result back so the model can use it.
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": str(result)}
            )

    return "Stopped: too many tool calls without a final answer."
