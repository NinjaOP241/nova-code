from typing import Any

from config.config import Config
from tools.base import Tool, ToolInvocation, ToolKind, ToolResult
from tools.mcp.client import MCPClient, MCPToolInfo


class MCPTool(Tool):
    def __init__(
        self,
        config: Config,
        client: MCPClient,
        tool_info: MCPToolInfo,
        tool_name: str,
    ) -> None:
        super().__init__(config)
        self._client = client
        self._tool_info = tool_info
        self.name = tool_name
        self.description = tool_info.description

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": self._tool_info.input_schema.get("properties", {}),
            "required": self._tool_info.input_schema.get("required", []),
        }

    def is_mutating(self, params: dict[str, Any]) -> bool:
        return True

    kind = ToolKind.MCP

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        try:
            result = await self._client.call_tool(
                self._tool_info.name, invocation.params
            )
            output = result.get("output", "")
            is_error = result.get("is_error", False)

            if is_error:
                return ToolResult.error_result(output)

            return ToolResult.success_result(output)
        except Exception as e:
            return ToolResult.error_result(
                f"Failed to execute MCP tool '{self.name}': {e}"
            )
