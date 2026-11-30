from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from agent.types import AgentName
from client.response import TokenUsage
from config.config import Config
from prompts.main_agent import get_main_agent_system_prompt
from prompts.subagent import get_subagent_system_prompt
from tools.base import Tool
from utils.text import count_tokens


@dataclass
class MessageItem:
    """
    Represents one message in our conversation history.

    The to_dict() method converts this object into the dictionary format
    expected by the LLM API.
    """

    # Who sent this message: "user", "assistant", or "tool".
    role: str

    # The actual text content of the message.
    # For tool messages, this contains the tool's output.
    content: str

    # If this message is a tool call, this field contains the unique tool call ID.
    tool_call_id: str | None = None

    # Stores the tool calls requested by the assistant.
    #
    # For example, the assistant might ask to execute:
    # {"name": "read_file", "arguments": {"path": "main.py"}}
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    # Locally estimated token count for THIS message, calculated
    # using tiktoken.
    #
    # This is NOT the actual token usage reported by the LLM.
    # We maintain it so the ContextManager can estimate the size
    # of individual messages and selectively prune old tool outputs
    # without having to recalculate their token counts every time.
    token_count: int | None = None

    # Records when this message's old tool output was pruned.
    pruned_at: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        """
        Convert MessageItem into the dictionary format expected by the LLM API.

        The LLM API doesn't know about our MessageItem class.
        It expects ordinary dictionaries containing fields such as
        role, content, tool_calls, and tool_call_id.

        We only include optional fields when they have values.
        """

        # Every message must have a role.
        result: dict[str, Any] = {
            "role": self.role,
            "content": self.content or "",
        }

        if self.tool_call_id:
            result["tool_call_id"] = self.tool_call_id

        if self.tool_calls:
            result["tool_calls"] = self.tool_calls

        return result


class ContextManager:

    # Protect the most recent 40,000 tokens of tool output from pruning.
    # Older tool outputs beyond this limit become candidates for pruning.
    TOOL_OUTPUT_PROTECT_TOKENS = 40_000

    # Only perform pruning if at least 20,000 tokens of older tool output
    # are eligible to be cleared.
    MIN_TOOL_OUTPUT_PRUNE_TOKENS = 20_000

    def __init__(
        self,
        config: Config,
        user_memory: str | None = None,
        tools: list[Tool] | None = None,
        agent_name: AgentName = AgentName.MAIN_AGENT,
        subagent_system_prompt: str | None = None,
    ) -> None:
        self._system_prompt: str = (
            get_main_agent_system_prompt(config, user_memory, tools)
            if agent_name == AgentName.MAIN_AGENT
            else subagent_system_prompt
        )
        self.config = config
        self._model_name = config.model_name

        # Actual conversation history.
        #
        # This contains user messages, assistant messages, and tool results.
        # The system prompt is stored separately in _system_prompt.
        self._messages: list[MessageItem] = []

        # Token usage from the most recent agent LLM request, used to track context length.
        self._latest_usage = TokenUsage()

        # Cumulative token usage across all LLM requests in the session, including compaction.
        self._session_total_usage = TokenUsage()

    def add_user_message(self, content: str) -> None:
        """
        Add a new message sent by the user to conversation history.
        """

        item = MessageItem(
            role="user",
            content=content,
            # Estimate the token count now so that we don't have to
            # repeatedly calculate it later.
            token_count=count_tokens(
                content,
                self._model_name,
            ),
        )

        # Append the message to the conversation history.
        self._messages.append(item)

    def add_assistant_message(
        self,
        content: str,
        tool_calls: dict[str, Any] | None = None,
    ) -> None:
        """
        Add the assistant's response to conversation history.

        An assistant message can contain:
        1. Normal text written by the LLM.
        2. Tool calls requested by the LLM.
        3. Both text and tool calls.
        """

        item = MessageItem(
            role="assistant",
            # The LLM may return None/empty content when it only wants
            # to call a tool. We normalize that to an empty string.
            content=content or "",
            # Estimate tokens for the assistant's text content.
            token_count=count_tokens(
                content or "",
                self._model_name,
            ),
            # Store the tool calls requested by the assistant, if any.
            tool_calls=tool_calls or [],
        )

        self._messages.append(item)

    def add_tool_result(self, tool_call_id: str, content: str) -> None:
        """
        Add the output returned by a tool to conversation history.

        Example:
        The assistant requests read_file("main.py").
        Our application executes the tool.
        The tool returns the file contents.
        We add that output here so the LLM can see it in its next request.
        """

        item = MessageItem(
            role="tool",
            content=content,
            tool_call_id=tool_call_id,
            token_count=count_tokens(
                content,
                self._model_name,
            ),
        )

        self._messages.append(item)

    def get_messages(self) -> list[dict[str, Any]]:
        """
        Return the complete conversation in the format expected by the LLM.

        The system prompt must come first, followed by the conversation history.

        This is what we pass to the LLM whenever we make a new request.
        """

        messages = []

        # The system prompt contains the agent's core instructions.
        # Add it at the beginning of every LLM request.
        if self._system_prompt:
            messages.append(
                {
                    "role": "system",
                    "content": self._system_prompt,
                }
            )

        # Convert each MessageItem into a regular dictionary.
        #
        # This also ensures that our internal fields such as token_count
        # and pruned_at are NOT sent to the LLM.
        for item in self._messages:
            messages.append(item.to_dict())

        return messages

    def needs_compaction(self) -> bool:
        """
        Check if the conversation history is getting too long and needs compaction.
        """

        context_window_limit = self.config.model.context_window
        current_tokens = self._latest_usage.total_tokens

        return current_tokens > (0.8 * context_window_limit)

    def set_latest_usage(self, usage: TokenUsage) -> None:
        """
        Update the token usage from the most recent LLM request.
        """

        self._latest_usage = usage

    def add_session_usage(self, usage: TokenUsage) -> None:
        """
        Add the token usage from the most recent LLM request to the cumulative session total.
        """

        self._session_total_usage += usage

    def replace_messages_with_summary(self, summary: str) -> None:
        """Replace the existing conversation history with a compact summary."""

        self._messages = []

        continuation_content = (
            "# Context Restoration (Previous Session Compacted)\n\n"
            "The earlier part of this session was compacted to free up context. "
            "The checkpoint below replaces it and is the authoritative record of what happened. "
            "Treat it as your own memory of the work, not as a new request from the user.\n\n"
            "How to use it:\n"
            "- Everything under COMPLETED ACTIONS is already done. Do not redo it.\n"
            "- USER REQUIREMENTS & PREFERENCES and DECISIONS MADE still apply.\n"
            "- Do not retry anything under FAILED APPROACHES unless you have a new reason to think it will work.\n"
            "- Tool outputs from before the checkpoint are gone. Re-read a file before you edit it; "
            "do not rely on remembered contents.\n\n"
            "<checkpoint>\n"
            f"{summary.strip()}\n"
            "</checkpoint>"
        )
        summary_message = MessageItem(
            role="user",
            content=continuation_content,
            token_count=count_tokens(continuation_content, self._model_name),
        )
        self._messages.append(summary_message)

        ack_content = (
            "Checkpoint loaded. I'll continue from NEXT STEPS without repeating "
            "completed work, and re-read files before editing them."
        )
        ack_message = MessageItem(
            role="assistant",
            content=ack_content,
            token_count=count_tokens(ack_content, self._model_name),
        )
        self._messages.append(ack_message)

        continue_content = (
            "Continue the work from NEXT STEPS now. Do not recap the checkpoint, do not ask "
            "whether to proceed, and do not repeat completed actions. Start by taking the next "
            "action (call the appropriate tool). If NEXT STEPS says the work is complete or is "
            "waiting on the user, reply with a brief status instead."
        )
        continue_message = MessageItem(
            role="user",
            content=continue_content,
            token_count=count_tokens(continue_content, self._model_name),
        )

        self._messages.append(continue_message)

    def prune_old_tool_outputs(self) -> int:
        """
        Clear the content of older tool results while protecting recent tool outputs.

        Returns the number of tool result messages pruned.
        """

        user_messages = [msg for msg in self._messages if msg.role == "user"]

        if len(user_messages) < 5:
            return 0

        new_content = (
            "[This tool output has been pruned to save context space. "
            "The original content is no longer available.]"
        )
        new_content_tokens = count_tokens(new_content, self._model_name)

        curr_tokens = 0
        tool_output_tokens_to_prune = 0
        tool_messages_to_prune: list[MessageItem] = []

        for msg in reversed(self._messages):
            if msg.role == "tool" and msg.tool_call_id:

                if msg.pruned_at is not None:
                    break

                tokens = (
                    msg.token_count
                    if msg.token_count is not None
                    else count_tokens(msg.content, self._model_name)
                )

                curr_tokens += tokens

                if curr_tokens > self.TOOL_OUTPUT_PROTECT_TOKENS:
                    tool_messages_to_prune.append(msg)
                    tool_output_tokens_to_prune += tokens

        estimated_tokens_reclaimed = tool_output_tokens_to_prune - (
            new_content_tokens * len(tool_messages_to_prune)
        )

        if estimated_tokens_reclaimed < self.MIN_TOOL_OUTPUT_PRUNE_TOKENS:
            return 0

        for msg in tool_messages_to_prune:
            msg.content = new_content
            msg.token_count = new_content_tokens
            msg.pruned_at = datetime.now()

        return len(tool_messages_to_prune)
