from pathlib import Path

from app.contracts import Component, ErrorCode, ModuleError, PromptStage


class Prompts:
    def __init__(self, directory: Path):
        self.directory = directory

    def load(self, stage: PromptStage) -> str:
        # Read on every turn so the developer can change the topic without a restart.
        try:
            sections = [
                (self.directory / name).read_text(encoding="utf-8")
                for name in ("assistant.md", "topic.md", f"{stage}.md")
            ]
        except (OSError, UnicodeError) as error:
            raise ModuleError(Component.PROMPTS, ErrorCode.UNAVAILABLE) from error
        if not all(section.strip() for section in sections):
            raise ModuleError(Component.PROMPTS, ErrorCode.INVALID_RESPONSE)
        return "\n\n".join(sections)
