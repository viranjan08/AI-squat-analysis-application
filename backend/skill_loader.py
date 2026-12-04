from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml

SKILL_DIR = Path(__file__).resolve().parent.parent / "skills" / "low_bar_squat_standard"
RULES_PATH = SKILL_DIR / "rules.yaml"
SKILL_MD_PATH = SKILL_DIR / "SKILL.md"


def load_skill_rules(rules_path: Path = RULES_PATH) -> dict[str, Any]:
    """Load the document-derived squat assessment rules dynamically from disk.

    Reading on each analysis run ensures that modifying rules.yaml immediately
    updates assessment criteria and thresholds without restarting or editing code.
    """
    with rules_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or "criteria" not in data:
        raise ValueError(f"Invalid skill rules file at {rules_path}")
    return data


def load_skill_markdown(md_path: Path = SKILL_MD_PATH) -> str:
    """Load the human-readable SKILL.md instructions for inspection/display."""
    return md_path.read_text(encoding="utf-8")
