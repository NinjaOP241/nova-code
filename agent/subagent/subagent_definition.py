from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent.types import AgentName


class SubagentDefinition(BaseModel):
    """
    Defines the configuration and behavior of a sub-agent.
    """

    # The Pydantic model configuration. We forbid extra fields to ensure that the sub-agent definition is strictly validated.
    model_config = ConfigDict(extra="forbid")

    # The name of the sub-agent.
    # Example: "codebase_investigator", "code_reviewer"
    name: str

    # Description shown to the MAIN agent.
    # Helps it decide when to delegate work to this specialist.
    description: str

    # The system prompt used to initialize the sub-agent.
    system_prompt: str

    # Optional model override. If unset, inherits the main agent's model.
    model: str | None = None

    # Controls which tools the sub-agent can access.
    allowed_tools: list[str] = Field(default_factory=list)

    # Whether the sub-agent can modify the workspace.
    may_modify_workspace: bool = False

    # Maximum number of agentic loop iterations.
    max_turns: int = Field(default=20, gt=1)

    # Maximum execution time in seconds.
    timeout_seconds: float = Field(default=600, gt=0)

    @model_validator(mode="after")
    def validate_name(self):
        if self.name == AgentName.MAIN_AGENT:
            raise ValueError("SubagentDefinition cannot have 'main_agent' as its name.")
        return self
