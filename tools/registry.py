import logging
from pathlib import Path
from typing import Any
from config.config import Config
from security.approval import ApprovalContext, ApprovalDecision, ApprovalManager
from tools.base import Tool, ToolInvocation, ToolResult
from tools.builtin import get_all_builtin_tools

logger = logging.getLogger(__name__)


class ToolRegistry:
    """
    Central place for managing all tools available to our AI coding agent.

    The registry maintains two collections:

    1. Regular tools implemented by our application (read_file, write_file, shell, etc.).
    2. Tools provided by external MCP servers (GitHub, PostgreSQL, etc.).

    It also provides methods to:
    - Register and remove tools.
    - Find a tool using its name.
    - Get all available tools.
    - Convert tools into the schema format understood by the LLM.
    - Validate, approve and execute tool calls.

    The Agent doesn't need to manage the internal dictionaries or
    the entire tool execution process itself. It can delegate those
    responsibilities to this registry.
    """

    def __init__(self, config: Config) -> None:
        # Stores regular tools, using their names as dictionary keys.
        #
        # Example:
        # {
        #     "read_file": ReadFileTool instance,
        #     "write_file": WriteFileTool instance,
        #     "shell": ShellTool instance
        # }
        #
        # We store actual Python objects here because we need their
        # execute() methods when the LLM requests a tool.
        self._tools: dict[str, Tool] = {}

        # Stores MCP tools, using their names as dictionary keys.
        self._mcp_tools: dict[str, Tool] = {}

        self.config = config

    def register_tool(self, tool: Tool) -> None:
        """
        Add a regular tool to the registry.

        The tool's name is used as the dictionary key, so we can
        retrieve the tool later using that name.
        """

        # Check whether a tool with the same name is already registered.
        if tool.name in self._tools:
            # Registering another tool with the same name will replace
            # the previously registered tool.
            logger.warning(f"Overwriting existing tool: {tool.name}")

        # Store the actual tool instance in the dictionary.
        #
        # Example:
        # self._tools["read_file"] = ReadFileTool(config)
        self._tools[tool.name] = tool

        logger.debug(f"Registered tool: {tool.name}")

    def register_mcp_tool(self, tool: Tool) -> None:
        """
        Add an MCP tool to the registry.
        """

        self._mcp_tools[tool.name] = tool
        logger.debug(f"Registered mcp tool: {tool.name}")

    def unregister(self, tool_name: str) -> bool:
        """
        Remove a regular tool from the registry.

        Returns:
            True  - if the tool was found and removed.
            False - if the tool was not found.
        """

        # Check whether the requested tool exists in our regular tools.
        if tool_name in self._tools:
            del self._tools[tool_name]

            # Remove the tool from the dictionary.
            # It will no longer be available through this registry.
            return True

        # The requested tool was not found.
        return False

    def get(self, tool_name: str) -> Tool | None:
        """
        Find and return an actual tool instance using its name.

        The tool could be either a regular tool or an MCP tool.

        Returns:
            Tool instance - if a matching tool is found.
            None         - if no matching tool exists.
        """

        if tool_name in self._tools:
            return self._tools[tool_name]
        elif tool_name in self._mcp_tools:
            return self._mcp_tools[tool_name]
        return None

    def get_tools(self) -> list[Tool]:
        """
        Collect all available tool instances into a single list.

        Our tools are stored in two separate dictionaries, but sometimes
        we need to work with all of them together.

        This method combines regular tools and MCP tools into one list.

        It also applies the allowed_tools configuration, if provided,
        to determine which tools should actually be available to the Agent.
        """

        # None means there is no allowlist restriction.
        # Return every registered built-in and MCP tool.
        if self.config.allowed_tools is None:
            return [
                *self._tools.values(),
                *self._mcp_tools.values(),
            ]

        # Return only the tools included in the allowlist.
        tools: list[Tool] = []
        for tool_name in self.config.allowed_tools:
            tool = self.get(tool_name)
            if tool:
                tools.append(tool)

        return tools

    def get_schemas(self) -> list[dict[str, Any]]:
        """
        Convert all available tools into OpenAI-compatible schemas.

        The LLM doesn't receive our actual Python tool objects.
        It only needs descriptions of the available tools and their parameters.

        Every Tool instance inherits to_openai_schema() from the base Tool class.
        We call that method to generate the schema for each available tool.

        The returned list can then be passed to our LLM client.
        """

        return [tool.to_openai_schema() for tool in self.get_tools()]

    async def invoke(
        self,
        tool_name: str,
        params: dict[str, Any],
        cwd: Path,
        approval_manager: ApprovalManager,
    ) -> ToolResult:
        """
        Handle the complete process of invoking a tool.

        The Agent calls this method after the LLM requests a tool.

        This method takes care of:
        1. Finding the requested tool.
        2. Validating the supplied parameters.
        3. Triggering the before-tool hooks.
        4. Checking whether the operation requires approval.
        5. Executing the tool.
        6. Handling unexpected execution errors.
        7. Triggering the after-tool hooks.

        Instead of making the Agent manage all these steps itself,
        we centralize the tool invocation process here.
        """

        # ---------------------------------------------------------
        # STEP 1: Find the requested tool.
        # ---------------------------------------------------------

        if (
            self.config.allowed_tools is not None
            and tool_name not in self.config.allowed_tools
        ):
            return ToolResult.error_result(
                f"Tool is not allowed: {tool_name}",
                metadata={"tool_name": tool_name, "reason": "not_allowed"},
            )

        tool = self.get(tool_name)
        if tool is None:
            return ToolResult.error_result(
                f"Tool not found: {tool_name}",
                metadata={"tool_name": tool_name, "reason": "not_found"},
            )

        # ---------------------------------------------------------
        # STEP 2: Validate the arguments supplied by the LLM.
        # ---------------------------------------------------------

        # Each tool defines its own parameter schema.
        # validate_params() checks the supplied arguments against that schema.
        validation_errors = tool.validate_params(params)

        # A non-empty list means that one or more parameters are invalid.
        if validation_errors:
            result = ToolResult.error_result(
                f"Invalid parameters: {'; '.join(validation_errors)}",
                metadata={
                    "tool_name": tool_name,
                    "validation_errors": validation_errors,
                },
            )

            return result

        # ---------------------------------------------------------
        # STEP 3: Actually execute the tool.
        # ---------------------------------------------------------
        invocation = ToolInvocation(
            params=params,
            cwd=cwd,
        )

        tool_confirmation = tool.get_confirmation(invocation)
        if tool_confirmation:
            approval_context = ApprovalContext(
                tool_name=tool_name,
                parameters=params,
                is_mutating=tool.is_mutating(params),
                affected_paths=tool_confirmation.affected_paths,
                command=tool_confirmation.command,
                is_dangerous=tool_confirmation.is_dangerous,
            )

            # Ask the approval manager what should happen with this operation.
            approval_decision = approval_manager.check_approval(approval_context)

            # The safety policy has rejected this operation.
            if approval_decision == ApprovalDecision.REJECTED:
                result = ToolResult.error_result(
                    f"Operation rejected by safety policy",
                    metadata={
                        "tool_name": tool_name,
                        "approval_context": approval_context.to_dict(),
                    },
                )

                return result
            elif approval_decision == ApprovalDecision.NEEDS_CONFIRMATION:
                # Ask the user to approve or reject the operation.
                approved = approval_manager.request_confirmation(tool_confirmation)

                # If the user rejects it, return an error.
                if not approved:
                    result = ToolResult.error_result(
                        f"Operation rejected by user",
                        metadata={
                            "tool_name": tool_name,
                            "approval_context": approval_context.to_dict(),
                        },
                    )

                    return result

        result = None
        try:
            result = await tool.execute(invocation)
        except Exception as e:
            logger.exception(f"Tool {tool_name} raised unexpected error")
            result = ToolResult.error_result(
                f"Internal error: {str(e)}",
                metadata={
                    "tool_name": tool_name,
                },
            )

        return result


def create_default_registry(
    config: Config,
    include_subagents: bool = True,
) -> ToolRegistry:
    """
    Create and populate a registry with the application's default tools.

    Called by Session.__init__() to initialize the session's tool registry.

    It creates the registry, instantiates all built-in tools,
    creates the default subagent tools, and registers them.
    """

    from tools.subagents import SubagentTool, get_default_subagent_definitions

    # Create a new registry with the application configuration.
    registry = ToolRegistry(config)

    # Get all built-in tool classes and register an instance of each.
    #
    # get_all_builtin_tools() returns classes, not instances.
    # We create each instance by passing the application config.
    #
    # Example:
    # ReadFileTool(config)
    # WriteFileTool(config)
    # ShellTool(config)
    for tool_class in get_all_builtin_tools():
        registry.register_tool(tool_class(config))

    # Subagents cannot call other subagents
    # include_subagents is False when creating a subagent's registry
    if include_subagents:
        # Create and register sub-agent tools based on their definitions.
        # User can override the default sub-agent definitions
        subagent_definitions = [*get_default_subagent_definitions(), *config.subagents]
        for subagent_definition in subagent_definitions:
            registry.register_tool(SubagentTool(config, subagent_definition))

    return registry
