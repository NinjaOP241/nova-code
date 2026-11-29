from dataclasses import dataclass, field
from enum import Enum
import json
import os
from pathlib import Path
from typing import Any

from config.config import MCPServerConfig
from fastmcp import Client
from fastmcp.client.transports import StdioTransport, StreamableHttpTransport


class MCPServerStatus(str, Enum):
    """Represents the connection state of an MCP server."""

    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    ERROR = "error"


@dataclass
class MCPToolInfo:
    """
    Stores information about a tool discovered from an MCP server.

    This is metadata about the tool, not the actual tool implementation.
    MCPTool uses this information to create an adapter for novacode.
    """

    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    server_name: str = ""


class MCPClient:
    """
    Handles communication with a single MCP server.

    Responsible for:
    - Creating the appropriate transport (stdio or Streamable HTTP).
    - Establishing and closing the connection.
    - Discovering the tools provided by the server.
    - Forwarding tool execution requests to the server.
    """

    def __init__(
        self,
        server_name: str,
        config: MCPServerConfig,
        cwd: Path,
    ) -> None:
        self.server_name = server_name
        self.config = config
        self.cwd = cwd

        self.status = MCPServerStatus.DISCONNECTED

        # FastMCP client responsible for communicating with the MCP server.
        self._client: Client | None = None

        # Stores discovered tool metadata, indexed by tool name.
        self._tools: dict[str, MCPToolInfo] = dict()

    @property
    def tools(self) -> list[MCPToolInfo]:
        """Returns a list of tools discovered from the MCP server."""
        return list(self._tools.values())

    def _create_transport(self) -> StdioTransport | StreamableHttpTransport:
        """
        Creates the appropriate transport based on the server configuration.

        stdio: Launches a local MCP server process.
        HTTP: Connects to an already-running MCP server through its URL.
        """

        if self.config.command:
            # Inherit the current environment variables for the subprocess.
            env = os.environ.copy()

            # Override or add environment variables from the MCP server configuration.
            env.update(self.config.env)

            return StdioTransport(
                command=self.config.command,
                args=self.config.args,
                env=env,
                cwd=str(self.config.cwd or self.cwd),
                log_file=Path(os.devnull),
            )

        # For remote servers, connect directly to their Streamable HTTP endpoint.
        return StreamableHttpTransport(
            url=self.config.url,
            headers=self.config.headers,
        )

    async def connect(self) -> None:
        """
        Connects to the MCP server and discovers its available tools.

        Tool discovery happens during initialization, so we don't need to
        call list_tools() every time the LLM invokes an MCP tool.
        """

        if (
            self.status == MCPServerStatus.CONNECTED
            or self.status == MCPServerStatus.CONNECTING
        ):
            return

        self.status = MCPServerStatus.CONNECTING

        try:
            # Create the FastMCP Client based on the transport
            self._client = Client(transport=self._create_transport())

            # Enter the client's context, establishing the session and performing automatic initialization.
            await self._client.__aenter__()

            # Ask the MCP server which tools it provides.
            tool_result = await self._client.list_tools()

            # Store each tool's metadata locally for later registration.
            for tool in tool_result:
                self._tools[tool.name] = MCPToolInfo(
                    name=tool.name,
                    description=tool.description or "",
                    input_schema=tool.input_schema,
                    server_name=self.server_name,
                )

            self.status = MCPServerStatus.CONNECTED
        except Exception:
            self.status = MCPServerStatus.ERROR
            raise

    async def disconnect(self) -> None:
        """Closes the MCP connection and clears the discovered tool information."""

        if self._client:
            # Close the MCP session and release its underlying transport.
            await self._client.__aexit__(None, None, None)
            self._client = None

        self._tools.clear()
        self.status = MCPServerStatus.DISCONNECTED

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Executes a tool on the connected MCP server and converts its response
        into a format that Nova Code can handle.
        """

        if self._client is None or self.status != MCPServerStatus.CONNECTED:
            raise RuntimeError(
                f"Cannot call tool '{tool_name}' because the MCP server "
                f"'{self.server_name}' is not connected."
            )

        # Forward the tool name and arguments to the actual MCP server.
        result = await self._client.call_tool(
            tool_name,
            arguments,
            raise_on_error=False,
        )

        output = [
            formatted
            for block in result.content
            if (formatted := self._format_content_block(block))
        ]

        if not output:
            structured_data = result.structured_content or result.data

            if structured_data is not None:
                if hasattr(structured_data, "model_dump"):
                    structured_data = structured_data.model_dump(mode="json")

                output.append(
                    json.dumps(
                        structured_data, indent=2, ensure_ascii=False, default=str
                    )
                )

        if not output:
            output.append("The MCP tool returned no content.")

        return {
            "output": "\n\n".join(output),
            "is_error": result.is_error,
        }

    def _format_content_block(self, block: Any) -> str | None:
        block_type = getattr(block, "type", None)

        if block_type == "text":
            return block.text

        if block_type == "resource_link":
            return f"Resource: {block.name}\nURI: {block.uri}"

        if block_type == "resource":
            resource = block.resource
            text = getattr(resource, "text", None)

            if text is not None:
                return text

            mime_type = getattr(resource, "mimeType", "unknown")
            uri = getattr(resource, "uri", "unknown")

            return f"[Embedded resource: {mime_type}]\nURI: {uri}"

        if block_type in {"image", "audio"}:
            mime_type = getattr(block, "mimeType", "unknown")
            return f"[{block_type.capitalize()} content: {mime_type}]"

        return f"[Unsupported MCP content: {type(block).__name__}]"
