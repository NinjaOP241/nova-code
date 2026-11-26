from enum import Enum


class AgentName(str, Enum):
    MAIN_AGENT = "main_agent"
    CODEBASE_INVESTIGATOR = "codebase_investigator"
    CODE_REVIEWER = "code_reviewer"
