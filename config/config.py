from enum import Enum
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from agent.subagent.subagent_definition import SubagentDefinition


class ModelConfig(BaseModel):
    """Settings that control which LLM model we use and how it behaves."""

    # The name of the LLM model to use.
    name: str = "cohere/north-mini-code:free"

    # Controls the randomness of the LLM's responses.
    # Lower values produce more predictable output;
    # higher values produce more varied and creative output.
    temperature: float = Field(default=1, ge=0.0, le=2.0)

    # The maximum context size we expect the model to support.
    context_window: int = 256_000


DEFAULT_EXCLUDE_PATTERNS = [
    "*KEY*",
    "*TOKEN*",
    "*SECRET*",
]


class ShellEnvironmentPolicy(BaseModel):
    """
    Controls which environment variables are passed to shell subprocesses.
    """

    ignore_default_excludes: bool = False

    # Additional patterns supplied by the user.
    exclude_patterns: list[str] = Field(default_factory=list)

    set_vars: dict[str, str] = Field(default_factory=dict)


class ApprovalPolicy(str, Enum):
    # Ask for approval before executing mutating operations.
    # Read-only operations are allowed automatically.
    ON_REQUEST = "on_request"

    # Ask for approval only when a tool operation fails,
    # such as before retrying or attempting a recovery action.
    ON_FAILURE = "on_failure"

    # Automatically approve operations classified as safe
    # and reject operations classified as unsafe without prompting.
    AUTO = "auto"

    # Automatically approve file-edit operations.
    # Ask for approval before other operations that require confirmation.
    AUTO_EDIT = "auto_edit"

    # Never prompt for approval.
    # Reject operations that require user approval.
    NEVER = "never"

    # Automatically approve all operations, including unsafe ones,
    # without asking for confirmation.
    YOLO = "yolo"


class MCPServerConfig(BaseModel):
    """
    Configuration for connecting to an MCP server.

    Supports two transports:
    - stdio: Launches a local MCP server process.
    - Streamable HTTP: Connects to an already-running MCP server via URL.

    Exactly one transport must be configured for each server.
    """

    # Whether to connect to this server during initialization.
    enabled: bool = True

    # Timeout (seconds) for the initial connection and tool discovery.
    startup_timeout_sec: int = 10

    # stdio transport: executable and arguments used to launch the server.
    command: str | None = None
    args: list[str] = Field(default_factory=list)

    # Streamable HTTP transport: URL of the running MCP server endpoint.
    url: str | None = None

    # Environment variables passed to the local MCP server process.
    env: dict[str, str] = Field(default_factory=dict)

    # HTTP headers used when connecting to a remote MCP server.
    headers: dict[str, str] = Field(default_factory=dict)

    # Working directory from which novacode launches the local MCP server process.
    cwd: Path | None = None

    @model_validator(mode="after")
    def validate_transport(self) -> MCPServerConfig:
        """Ensure that exactly one transport (stdio or HTTP) is configured."""

        has_command = self.command is not None
        has_url = self.url is not None

        if not has_command and not has_url:
            raise ValueError(
                "MCPServerConfig must have either a command (stdio) or a url (Streamable HTTP) configured."
            )

        if has_command and has_url:
            raise ValueError(
                "MCPServerConfig cannot have both a command (stdio) and a url (Streamable HTTP) configured."
            )

        if has_command and self.headers:
            raise ValueError(
                "HTTP headers can only be used with Streamable HTTP transport."
            )

        if has_url and self.env:
            raise ValueError(
                "Environment variables can only be used with stdio transport."
            )

        return self


class Config(BaseModel):
    """
    Central configuration for the AI agent.

    Groups all agent settings—LLM parameters, working directory, tool
    permissions, approval policies, hooks, MCP servers, and instructions
    into one validated object that can be accessed throughout the application.
    """

    model: ModelConfig = Field(default_factory=ModelConfig)

    cwd: Path = Field(default_factory=Path.cwd)

    shell_environment_policy: ShellEnvironmentPolicy = Field(
        default_factory=ShellEnvironmentPolicy,
    )

    approval_policy: ApprovalPolicy = ApprovalPolicy.ON_REQUEST

    # Maximum number of iterations the agentic loop can execute
    # while processing a single user request.
    max_turns: int = 100

    # A list of MCP servers to connect to. Each server can be configured
    # to use either stdio or Streamable HTTP transport.
    mcp_servers: dict[str, MCPServerConfig] = Field(default_factory=dict)

    # A list of allowed tool names for the agent. If None, all tools are allowed.
    allowed_tools: list[str] | None = None

    developer_instructions: str | None = None
    user_instructions: str | None = None

    # For debugging purposes, to print logger messages to the console.
    debug: bool = False

    subagents: list[SubagentDefinition] = Field(default_factory=list)

    @property
    def api_key(self) -> str | None:
        return os.environ.get("API_KEY")

    @property
    def base_url(self) -> str | None:
        return os.environ.get("BASE_URL")

    # Convenience properties let other parts of the application access
    # commonly used nested settings without writing config.model.name.
    #
    # For example:
    #     config.model.name
    # can also be accessed as:
    #     config.model_name
    @property
    def model_name(self) -> str:
        return self.model.name

    @model_name.setter
    def model_name(self, value: str) -> None:
        # Keep the nested ModelConfig as the single source of truth.
        self.model.name = value

    @property
    def temperature(self) -> float:
        return self.model.temperature

    @temperature.setter
    def temperature(self, value: float) -> None:
        self.model.temperature = value

    def validate(self) -> list[str]:
        errors: list[str] = []

        if not self.api_key:
            errors.append("No API key found. Set API_KEY in your .env file")

        if not self.cwd.exists():
            errors.append(f"Working directory does not exist: {self.cwd}")

        return errors

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
