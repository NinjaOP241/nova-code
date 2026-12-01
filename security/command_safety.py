import re
from enum import Enum


class CommandRisk(str, Enum):
    SAFE = "safe"
    DANGEROUS = "dangerous"
    UNKNOWN = "unknown"


DANGEROUS_COMMAND_PATTERNS = (
    # Destructive filesystem operations
    r"\brm\s+-[^\s]*[rf][^\s]*(?:\s|$)",
    r"\brmdir\b",
    r"\b(?:del|erase)\s+",
    # Disk operations
    r"\bdd\s+if=",
    r"\b(?:mkfs|fdisk|parted|diskpart)\b",
    r"\b(?:Clear-Disk|Format-Volume)\b",
    # System control
    r"\b(?:shutdown|reboot|halt|poweroff|Stop-Computer|Restart-Computer)\b",
    r"\binit\s+[06]\b",
    # Dangerous permission changes
    r"\bchmod\s+(?:-R\s+)?777\s+",
    r"\bchown\s+-R\s+",
    # Network exposure and remote code execution
    r"\b(?:nc|netcat)\s+-l\b",
    r"\b(?:curl|wget)\b.*\|\s*(?:bash|sh)\b",
    # Fork bomb
    r":\(\)\s*\{",
)


# Only simple, recognized commands are eligible for automatic approval.
# Commands containing shell operators or substitutions are not allowlisted.
SAFE_COMMAND_PATTERNS = (
    r"(?:pwd|whoami|hostname|uname|date|uptime)",
    r"(?:ls|dir|cat|head|tail|wc)(?:\s+[A-Za-z0-9_./\\:-]+)*",
    r"git\s+(?:status|log|diff|show)(?:\s+[A-Za-z0-9_./\\:-]+)*",
    r"(?:npm|yarn|pnpm)\s+(?:list|ls)(?:\s+[A-Za-z0-9_./\\:-]+)*",
    r"pip\s+(?:list|show|freeze)(?:\s+[A-Za-z0-9_./\\:-]+)*",
    r"cargo\s+tree(?:\s+[A-Za-z0-9_./\\:-]+)*",
)


# Do not auto-approve commands containing shell composition or expansion.
SHELL_SYNTAX_PATTERN = re.compile(r"[;&|<>`$()\r\n]")


def classify_command(command: str) -> CommandRisk:
    """Classify a shell command using conservative pattern matching."""

    command = command.strip()

    if not command:
        return CommandRisk.UNKNOWN

    if any(
        re.search(pattern, command, re.IGNORECASE)
        for pattern in DANGEROUS_COMMAND_PATTERNS
    ):
        return CommandRisk.DANGEROUS

    if SHELL_SYNTAX_PATTERN.search(command):
        return CommandRisk.UNKNOWN

    if any(
        re.fullmatch(pattern, command, re.IGNORECASE)
        for pattern in SAFE_COMMAND_PATTERNS
    ):
        return CommandRisk.SAFE

    return CommandRisk.UNKNOWN
