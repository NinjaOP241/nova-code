from typing import Any

from client.llm_client import LLMClient
from client.response import StreamEventType, TokenUsage
from context.manager import ContextManager

import logging

from prompts.context_compaction import get_compression_prompt

logger = logging.getLogger(__name__)


class ContextCompactor:
    """Generates a concise summary of conversation history."""

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm_client = llm_client

    def _format_messages_for_compaction(
        self,
        messages: list[dict[str, Any]],
    ) -> str:
        """Format conversation history into a readable structure for summarization."""

        output = ["# Conversation History"]

        message_number = 0

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content") or ""

            if role == "system":
                continue

            message_number += 1

            if role == "user":
                output.append(f"## Message {message_number} — User\n\n{content}")

            elif role == "assistant":
                section = [f"## Message {message_number} — Assistant"]

                if content:
                    section.append(content)

                if msg.get("tool_calls"):
                    section.append("### Tool Calls")

                    for tool_call in msg["tool_calls"]:
                        function = tool_call.get("function", {})
                        tool_name = function.get("name", "unknown")
                        arguments = function.get("arguments", "{}")
                        call_id = tool_call.get("id", "unknown")

                        section.append(
                            f"- **Tool:** {tool_name}\n"
                            f"  **Call ID:** {call_id}\n"
                            f"  **Arguments:** {arguments}"
                        )

                output.append("\n\n".join(section))

            elif role == "tool":
                tool_id = msg.get("tool_call_id", "unknown")

                output.append(
                    f"## Message {message_number} — Tool Result\n"
                    f"**Tool Call ID:** {tool_id}\n\n"
                    f"{content}"
                )

            else:
                output.append(f"## Message {message_number} — {role}\n\n{content}")

        return "\n\n---\n\n".join(output)

    async def summarize(
        self,
        context_manager: ContextManager,
    ) -> tuple[str | None, TokenUsage | None]:
        """
        Generate a summary of the current conversation using a separate LLM request.

        Returns the generated summary and token usage.
        Does not modify the original conversation history.
        """

        messages = context_manager.get_messages()

        compression_messages = [
            {
                "role": "system",
                "content": get_compression_prompt(),
            },
            {
                "role": "user",
                "content": self._format_messages_for_compaction(messages),
            },
        ]

        try:
            summary = None
            usage = None
            async for event in self._llm_client.chat_completion(
                compression_messages,
                stream=False,
            ):
                if event.type == StreamEventType.MESSAGE_COMPLETE:
                    usage = event.usage

                    if event.text_delta:
                        summary = event.text_delta.content or ""

            if not summary or not usage:
                logger.warning("Context compaction returned no summary or usage.")
                return None, None

            return summary, usage
        except Exception as e:
            logger.exception("Error during context compaction: %s", e)
            return None, None
