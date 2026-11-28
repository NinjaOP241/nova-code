import importlib
import inspect
import logging
from pathlib import Path
import sys
from types import ModuleType

from config.config import Config
from config.loader import get_config_dir
from tools.base import Tool
from tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class CustomToolDiscovery:
    """
    Discovers custom tools from user-level and project-level directories
    and registers them with the ToolRegistry.
    """

    def __init__(self, config: Config, registry: ToolRegistry):
        self.config = config
        self.registry = registry

    def _load_tool_modules(self, file_path: Path) -> ModuleType:
        """
        Dynamically loads a Python file as a module.

        Args:
            file_path: Path to the Python file to load.

        Returns:
            The loaded Python module.

        Raises:
            ImportError: If a module specification or loader cannot be created.
        """

        module_name = f"discovered_custom_tool_{file_path.stem}"

        # Create a module specification from the file_path, to dynamically load the Python file as a module named module_name.
        # Python needs this ModuleSpec to load a module
        spec = importlib.util.spec_from_file_location(module_name, file_path)

        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load spec from {file_path}")

        # Create the empty module object and register it before execution.
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module

        # Execute the module, making its classes and functions available
        # as attributes of the module.
        spec.loader.exec_module(module)
        return module

    def _find_tool_classes(self, module: ModuleType) -> list[type[Tool]]:
        """
        Finds Tool subclasses defined in the given module.

        Excludes the base Tool class and classes imported from other modules.

        Args:
            module: The module to inspect for custom tool classes.

        Returns:
            A list of Tool subclass definitions found in the module.
        """

        tools: list[type[Tool]] = []

        for obj in vars(module).values():
            if (
                inspect.isclass(obj)
                and issubclass(obj, Tool)
                and obj is not Tool
                # Avoid accidentally discovering Tool subclasses imported
                # from other modules. We only want classes defined in this file.
                and obj.__module__ == module.__name__
            ):
                tools.append(obj)

        return tools

    def discover_from_directory(self, directory: Path) -> None:
        """
        Discovers and registers custom tools from a directory.

        Recursively searches the directory's .novacode/tools subdirectory
        for Python files, loads each file, identifies its Tool subclasses,
        instantiates them, and registers them with the ToolRegistry.

        Files whose names start with double underscores are skipped.

        Args:
            directory: The root directory in which to look for custom tools.
        """

        tool_dir = directory / ".novacode" / "tools"

        if not tool_dir.is_dir():
            return

        # Discover all Python files in the tools directory and its subdirectories.
        for py_file in tool_dir.rglob("*.py"):
            try:
                # Ignore special Python files such as __init__.py.
                if py_file.name.startswith("__"):
                    continue

                module = self._load_tool_modules(py_file)
                tool_classes = self._find_tool_classes(module)

                for tool_class in tool_classes:
                    tool = tool_class(self.config)
                    self.registry.register_tool(tool)

            except Exception:
                logger.exception(f"Failed to discover tools from {py_file}")

    def discover_all(self) -> None:
        """
        Discovers and registers custom tools from both user-level and
        project-level tool directories.
        """

        self.discover_from_directory(get_config_dir())
        self.discover_from_directory(self.config.cwd)
