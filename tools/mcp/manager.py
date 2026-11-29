import asyncio

from config.config import Config
from tools.mcp.client import MCPClient, MCPServerStatus

import logging

from tools.mcp.tool import MCPTool
from tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class MCPManager:
    """
    Manages multiple MCP clients, with each client representing one MCP server.

    Responsible for:
    - Creating clients for configured and enabled MCP servers.
    - Connecting to multiple MCP servers concurrently.
    - Registering discovered MCP tools in Nova Code's ToolRegistry.
    - Disconnecting from all MCP servers during shutdown.
    """

    def __init__(self, config: Config):
        self.config = config

        # Stores one MCPClient for each configured server, identified by its name.
        self._clients: dict[str, MCPClient] = {}

        # Prevents MCP servers from being initialized more than once.
        self._initialized = False

    async def initialize(self) -> None:
        """
        Creates MCP clients and connects to all enabled MCP servers.
        """

        if self._initialized:
            return

        mcp_server_configs = self.config.mcp_servers

        if not mcp_server_configs:
            return

        for server_name, server_config in mcp_server_configs.items():
            if not server_config.enabled:
                continue

            self._clients[server_name] = MCPClient(
                server_name=server_name,
                config=server_config,
                cwd=self.config.cwd,
            )

        connection_tasks = [
            asyncio.wait_for(
                client.connect(),
                timeout=client.config.startup_timeout_sec,
            )
            for client in self._clients.values()
        ]

        results = await asyncio.gather(*connection_tasks, return_exceptions=True)

        for server_name, result in zip(self._clients, results):
            if isinstance(result, BaseException):
                logger.error(
                    "Failed to connect to MCP server '%s': %s",
                    server_name,
                    result,
                )

        self._initialized = True

    def register_tools(self, registry: ToolRegistry) -> int:
        """
        Registers discovered MCP tools in ToolRegistry.

        Only tools from successfully connected MCP servers are registered.

        Each tool gets a server-specific name to prevent naming conflicts
        when multiple MCP servers provide tools with the same name.

        Returns:
            The total number of MCP tools registered.
        """

        count = 0

        for client in self._clients.values():

            if client.status != MCPServerStatus.CONNECTED:
                continue

            for tool_info in client.tools:
                mcp_tool = MCPTool(
                    config=self.config,
                    client=client,
                    tool_info=tool_info,
                    tool_name=f"{client.server_name}__{tool_info.name}",
                )
                registry.register_mcp_tool(mcp_tool)
                count += 1

        return count

    async def shutdown(self) -> None:
        disconnection_tasks = [client.disconnect() for client in self._clients.values()]

        await asyncio.gather(*disconnection_tasks, return_exceptions=True)
        self._clients.clear()
        self._initialized = False
