from __future__ import annotations

"""Load the plain-text review skills bundled with eval_runner."""

import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SKILL_DIR = PROJECT_ROOT / "skills"

def get_skill(name: str) -> str | None:
    path = SKILL_DIR / f"{name}.md"
    if path.exists():
        return path.read_text(encoding="utf-8")
    parts = name.split("_", 1)
    if parts[0].isdigit():
        for f in SKILL_DIR.glob(f"{parts[0]}_*.md"):
            return f.read_text(encoding="utf-8")
    return None


def list_skills() -> list[str]:
    return sorted(f.stem for f in SKILL_DIR.glob("*.md"))


def fuzzy_match(query: str) -> str | None:
    """Fuzzy match: find skill whose key contains the query string."""
    q = query.lower().replace(" ", "_")
    for f in SKILL_DIR.glob("*.md"):
        if q in f.stem.lower():
            return f.read_text(encoding="utf-8")
    return None


_CHECKLIST_CACHE: dict[str, list[dict]] = {}


def _parse_checklist_from_text(name: str, text: str) -> list[dict]:
    """Parse ## 检查要点 section and return numbered items."""
    items = []
    in_checklist = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## 检查要点"):
            in_checklist = True
            continue
        if in_checklist:
            if stripped.startswith("## "):
                break
            m = re.match(r"^(\d+)\.\s+\*\*(.+?)\*\*", stripped)
            if m:
                items.append({"id": int(m.group(1)), "title": m.group(2)})
    return items


def parse_checklist(name: str) -> list[dict]:
    """
    Parse checklist items from a skill's ## 检查要点 section.

    Returns list of {"id": int, "title": str}.
    """
    if name in _CHECKLIST_CACHE:
        return _CHECKLIST_CACHE[name]

    text = get_skill(name)
    if text is None:
        return []

    items = _parse_checklist_from_text(name, text)
    _CHECKLIST_CACHE[name] = items
    return items


def parse_all_checklists() -> dict[str, list[dict]]:
    """Parse checklists for all skills."""
    result = {}
    for name in list_skills():
        items = parse_checklist(name)
        if items:
            result[name] = items
    return result


def get_review_template(name: str) -> str | None:
    """Extract review template from a skill's <!-- review_template ... --> section.

    Returns the template text, or None if not found.
    """
    text = get_skill(name)
    if text is None:
        return None
    m = re.search(r'<!-- review_template\n(.*?)-->', text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return None
