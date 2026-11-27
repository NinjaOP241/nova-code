from pathlib import Path

import frontmatter
from pydantic import ValidationError
import yaml

from agent.subagent.subagents import SubagentDefinition
from utils.errors import ConfigError

import logging

logger = logging.getLogger(__name__)


def _load_subagent_file(file_path: Path) -> SubagentDefinition:
    """Load and validate a single subagent Markdown file."""

    try:
        post = frontmatter.load(file_path)
    except (OSError, UnicodeError, yaml.YAMLError) as e:
        raise ConfigError(
            f"Failed to parse subagent file {file_path}: {e}",
            config_file=str(file_path),
        ) from e

    # Extract YAML frontmatter.
    metadata = post.metadata

    # Extract Markdown body as the system prompt.
    system_prompt = post.content.strip()

    if not system_prompt:
        raise ConfigError(
            f"Subagent file {file_path} is missing a system prompt in the Markdown body",
            config_file=str(file_path),
        )

    metadata["system_prompt"] = system_prompt

    # None represents inheriting the parent's effective model.
    if metadata.get("model") == "inherit":
        metadata["model"] = None

    try:
        return SubagentDefinition(**metadata)
    except ValidationError as e:
        raise ConfigError(
            f"Invalid subagent definition in {file_path}: {e}",
            config_file=str(file_path),
        ) from e


def load_subagents(
    cwd: Path,
    global_agents_dir: Path,
) -> list[SubagentDefinition]:
    """Load all subagent definitions from the global and project-specific directories."""

    project_agents_dir = cwd / ".novacode" / "agents"

    # project_agents_dir takes precedence over global_agents_dir, so we load both and merge them.
    directories = [
        global_agents_dir,
        project_agents_dir,
    ]

    agents: dict[str, SubagentDefinition] = {}

    for directory in directories:
        if not directory.is_dir():
            continue

        # Recursively search for Markdown files in the directory and its subdirectories.
        for file_path in directory.rglob("*.md"):

            if not file_path.is_file():
                continue

            try:
                subagent_config = _load_subagent_file(file_path)
            except ConfigError as e:
                logger.warning("%s", e)
                continue

            # Override any existing subagent with the same name. The last one found takes precedence.
            agents[subagent_config.name] = subagent_config

    return list(agents.values())
