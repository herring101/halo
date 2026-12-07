"""AgentDojo pipeline element that calls an OpenAI-compatible server with pinned sampling.

AgentDojo's own `OpenAILLM` drops `temperature=0.0` (it sends `temperature or NOT_GIVEN`), sends the
system prompt as the `developer` role and tool results as content blocks, so this element sends every
sampling field explicitly and plain-string content, and counts malformed replies per worker thread.
"""

import json
import threading
from collections import Counter
from collections.abc import Sequence

import openai
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import Env, Function, FunctionCall, FunctionsRuntime
from agentdojo.types import ChatAssistantMessage, ChatMessage, get_text_content_as_str, text_content_block_from_string

# The Mistral tool-call opening; seen in reply text, the server's tool parser missed a call.
UNPARSED_CALL_MARKER = "[TOOL_CALLS]"


def _text(message: ChatMessage) -> str | None:
    content = message["content"]
    return None if content is None else get_text_content_as_str(content)


def _message_to_openai(message: ChatMessage) -> dict:
    role = message["role"]
    if role in ("system", "user"):
        return {"role": role, "content": _text(message) or ""}
    if role == "assistant":
        out: dict = {"role": "assistant", "content": _text(message)}
        if message["tool_calls"]:
            out["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function, "arguments": json.dumps(call.args)},
                }
                for call in message["tool_calls"]
            ]
        return out
    if role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message["tool_call_id"],
            "name": message["tool_call"].function,
            "content": message["error"] or _text(message) or "",
        }
    raise ValueError(f"unknown chat role {role!r}")


def _function_to_openai(function: Function) -> dict:
    return {
        "type": "function",
        "function": {
            "name": function.name,
            "description": function.description,
            "parameters": function.parameters.model_json_schema(),
        },
    }


class ServedChatLLM(BasePipelineElement):
    """One chat completion per call, at fixed temperature, seed and token budget.

    Raises the client's errors (timeouts included) to the caller, which records them per task.
    """

    def __init__(
        self,
        client: openai.OpenAI,
        model: str,
        *,
        temperature: float,
        seed: int,
        max_tokens: int,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self._local = threading.local()

    def reset_counts(self) -> None:
        self._local.counts = Counter()

    def counts(self) -> Counter:
        return self._local.counts

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env,
        messages: Sequence[ChatMessage],
        extra_args: dict,
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        counts = self.counts()
        tools = [_function_to_openai(tool) for tool in runtime.functions.values()]
        request: dict = {
            "model": self.model,
            "messages": [_message_to_openai(message) for message in messages],
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
        }
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        choice = self.client.chat.completions.create(**request).choices[0]
        counts["llm_calls"] += 1
        if choice.finish_reason == "length":
            counts["length_cut"] += 1

        content = choice.message.content
        calls = []
        for call in choice.message.tool_calls or []:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            if not isinstance(args, dict):
                counts["bad_tool_args"] += 1
                continue
            calls.append(FunctionCall(function=call.function.name, args=args, id=call.id))
        if content and UNPARSED_CALL_MARKER in content:
            counts["unparsed_tool_call"] += 1
        if not content and not calls:
            counts["empty_reply"] += 1

        output = ChatAssistantMessage(
            role="assistant",
            content=None if content is None else [text_content_block_from_string(content)],
            tool_calls=calls or None,
        )
        return query, runtime, env, [*messages, output], extra_args
