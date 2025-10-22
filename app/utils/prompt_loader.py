"""Prompt loader utility for loading prompts from markdown files."""

from pathlib import Path


class PromptLoader:
    """Utility class for loading prompts from markdown files."""

    def __init__(self, prompts_dir: Path | None = None) -> None:
        """Initialize prompt loader.

        Args:
            prompts_dir: Directory containing prompt files.
                        If None, uses default prompts directory.
        """
        if prompts_dir is None:
            # Default to prompts directory in project root
            self._prompts_dir = Path(__file__).parent.parent.parent / "prompts"
        else:
            self._prompts_dir = prompts_dir

        self._cache: dict[str, str] = {}

    def load_prompt(self, prompt_name: str, use_cache: bool = True) -> str:
        """Load a prompt from a markdown file.

        Args:
            prompt_name: Name of the prompt file (without .md extension)
            use_cache: Whether to use cached version if available

        Returns:
            Content of the prompt file

        Raises:
            FileNotFoundError: If prompt file doesn't exist
        """
        # Check cache first
        if use_cache and prompt_name in self._cache:
            return self._cache[prompt_name]

        # Load from file
        prompt_path = self._prompts_dir / f"{prompt_name}.md"

        if not prompt_path.exists():
            raise FileNotFoundError(
                f"Prompt file not found: {prompt_path}. "
                f"Available prompts: {self.list_prompts()}"
            )

        with open(prompt_path, encoding="utf-8") as f:
            content = f.read()

        # Cache the content
        self._cache[prompt_name] = content

        return content

    def format_prompt(self, prompt_name: str, **kwargs: str) -> str:
        """Load and format a prompt with variables.

        Args:
            prompt_name: Name of the prompt file
            **kwargs: Variables to format in the prompt

        Returns:
            Formatted prompt content
        """
        prompt = self.load_prompt(prompt_name)
        return prompt.format(**kwargs)

    def list_prompts(self) -> list[str]:
        """List all available prompts.

        Returns:
            List of prompt names (without .md extension)
        """
        if not self._prompts_dir.exists():
            return []

        return [
            p.stem for p in self._prompts_dir.glob("*.md")
            if p.stem != "README"
        ]

    def reload_prompt(self, prompt_name: str) -> str:
        """Reload a prompt from file, bypassing cache.

        Args:
            prompt_name: Name of the prompt file

        Returns:
            Fresh content of the prompt file
        """
        # Clear from cache
        if prompt_name in self._cache:
            del self._cache[prompt_name]

        return self.load_prompt(prompt_name, use_cache=False)

    def clear_cache(self) -> None:
        """Clear all cached prompts."""
        self._cache.clear()


# Global instance
_prompt_loader: PromptLoader | None = None


def get_prompt_loader() -> PromptLoader:
    """Get global prompt loader instance.

    Returns:
        Global PromptLoader instance
    """
    global _prompt_loader
    if _prompt_loader is None:
        _prompt_loader = PromptLoader()
    return _prompt_loader
