from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from config.config import ApprovalPolicy
from security.command_safety import CommandRisk, classify_command
from tools.base import ToolConfirmation
from utils.paths import all_paths_within_workspace


class ApprovalDecision(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    NEEDS_CONFIRMATION = "needs_confirmation"


@dataclass
class ApprovalContext:
    """Contains the information needed to evaluate a tool operation."""

    tool_name: str
    parameters: dict[str, Any]
    is_mutating: bool
    affected_paths: list[Path]
    command: str | None = None
    is_dangerous: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "parameters": self.parameters,
            "is_mutating": self.is_mutating,
            "affected_paths": [str(path) for path in self.affected_paths],
            "command": self.command,
            "is_dangerous": self.is_dangerous,
        }


class ApprovalManager:
    def __init__(
        self,
        approval_policy: ApprovalPolicy,
        cwd: Path,
        confirmation_callback: Callable[[ToolConfirmation], bool] = None,
    ):
        self.approval_policy = approval_policy
        self.cwd = cwd
        self.confirmation_callback = confirmation_callback

    def _assess_command_approval(self, command: str) -> ApprovalDecision:
        """Determine whether a command is allowed, rejected, or needs confirmation."""

        # YOLO explicitly bypasses command safety checks.
        if self.approval_policy == ApprovalPolicy.YOLO:
            return ApprovalDecision.APPROVED

        command_risk = classify_command(command)

        # Known dangerous commands are rejected before applying other policies.
        if command_risk == CommandRisk.DANGEROUS:
            return ApprovalDecision.REJECTED

        if self.approval_policy == ApprovalPolicy.NEVER:
            # Only known safe commands are allowed. Everything else is rejected.
            if command_risk == CommandRisk.SAFE:
                return ApprovalDecision.APPROVED

            return ApprovalDecision.REJECTED

        if self.approval_policy in {
            ApprovalPolicy.AUTO,
            ApprovalPolicy.ON_FAILURE,
        }:
            return ApprovalDecision.APPROVED

        if self.approval_policy == ApprovalPolicy.AUTO_EDIT:
            # Automatically approve known safe commands.
            # Ask before executing commands that cannot be classified as safe.
            if command_risk == CommandRisk.SAFE:
                return ApprovalDecision.APPROVED

            return ApprovalDecision.NEEDS_CONFIRMATION

        if command_risk == CommandRisk.SAFE:
            return ApprovalDecision.APPROVED

        return ApprovalDecision.NEEDS_CONFIRMATION

    def check_approval(self, context: ApprovalContext) -> ApprovalDecision:
        # Assume read-only operations are safe
        if not context.is_mutating:
            return ApprovalDecision.APPROVED

        if context.command:
            command_decision = self._assess_command_approval(context.command)

            if command_decision != ApprovalDecision.APPROVED:
                return command_decision

        # Operations affecting files outside the working directory require approval.
        if not all_paths_within_workspace(context.affected_paths, self.cwd):
            return ApprovalDecision.NEEDS_CONFIRMATION

        if context.is_dangerous:
            if self.approval_policy == ApprovalPolicy.YOLO:
                return ApprovalDecision.APPROVED

            return ApprovalDecision.NEEDS_CONFIRMATION

        return ApprovalDecision.APPROVED

    def request_confirmation(self, confirmation: ToolConfirmation) -> bool:
        """Ask the application to obtain user confirmation for an operation."""

        if self.confirmation_callback:
            return self.confirmation_callback(confirmation)

        return False
