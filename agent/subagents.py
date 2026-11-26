from dataclasses import dataclass

from agent.types import AgentName
from prompts.subagent import get_subagent_system_prompt


@dataclass
class SubagentDefinition:
    # The name of the sub-agent.
    # Example:
    #   "codebase_investigator"
    #   "code_reviewer"
    name: AgentName

    # Description shown to the MAIN agent.
    # Helps it decide when to delegate work to this specialist.
    description: str

    # The system prompt that will be used to initialize the sub-agent.
    system_prompt: str

    # Optional model override. If unset, the subagent inherits the main agent's model.
    model: str | None = None

    # Controls which tools the sub-agent is allowed to access.
    allowed_tools: list[str] | None = None

    # Whether the sub-agent is allowed to modify the workspace.
    may_modify_workspace: bool = False

    # Maximum number of agentic loop iterations the sub-agent
    # is allowed to execute for one delegated task.
    max_turns: int = 20

    # Maximum amount of time the sub-agent is allowed to run,
    # expressed in seconds.
    timeout_seconds: float = 600

    def __post_init__(self) -> None:
        if self.name == AgentName.MAIN_AGENT:
            raise ValueError("SubagentDefinition cannot have 'main_agent' as its name.")


CODEBASE_INVESTIGATOR = SubagentDefinition(
    name="codebase_investigator",
    description=(
        "Read-only codebase investigator. USE for directory or package summaries, "
        "multi-file questions, unfamiliar areas, code-flow tracing, usage searches, "
        "architecture, comparisons, and impact analysis. MUST USE when the user "
        "explicitly requests delegation. DO NOT USE for one exact known file or one "
        "targeted lookup unless the user asks for a subagent. It cannot see this "
        "conversation, so pass a self-contained goal with scope, exclusions, and "
        "the requested evidence."
    ),
    system_prompt=get_subagent_system_prompt(AgentName.CODEBASE_INVESTIGATOR),
    model="particle-ai/particle-1:free",
    allowed_tools=["read_file", "grep", "glob", "list_dir"],
)

CODE_REVIEWER = SubagentDefinition(
    name="code_reviewer",
    description=(
        "Read-only specialist that statically reviews code for bugs, security issues, edge cases and "
        "convention violations, and returns a prioritized report. USE after a non-trivial implementation "
        "(3 or more files, roughly 50 or more new lines, or security-sensitive logic) or when the user asks "
        "for a review. DO NOT USE for trivial edits or for explaining code. It cannot run code or see git "
        "diffs, so the goal must list the exact file paths changed, what changed and why, and any focus areas."
    ),
    system_prompt=get_subagent_system_prompt(AgentName.CODE_REVIEWER),
    allowed_tools=["read_file", "grep", "glob", "list_dir"],
    max_turns=10,
    timeout_seconds=300,
)
