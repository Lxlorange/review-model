from __future__ import annotations

"""
In-memory skill cache with transparent .enc decryption at runtime.

- If SKILL_DECRYPT_KEY env var is set and .enc files exist:
  decrypts all *.md.enc into an in-memory dict on first access.
- If SKILL_DECRYPT_KEY is not set (local dev):
  falls back to reading *.md files directly.

Usage:
    from skill_store import get_skill, list_skills
"""

import logging
import os
import re
import base64
import hashlib
from pathlib import Path


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SKILL_DIR = PROJECT_ROOT / "skills"

_cache: dict[str, str] = {}
_initialized = False


def _derive_key(passphrase: str) -> bytes:
    return base64.urlsafe_b64encode(
        hashlib.sha256(passphrase.encode()).digest()
    )


def _init_cache():
    global _initialized, _cache
    if _initialized:
        return

    key_str = os.environ.get("SKILL_DECRYPT_KEY")
    if not key_str:
        _initialized = True
        return

    try:
        from cryptography.fernet import Fernet
        f = Fernet(_derive_key(key_str))
        for enc_path in SKILL_DIR.glob("*.md.enc"):
            stem = enc_path.name.replace(".md.enc", "")
            try:
                _cache[stem] = f.decrypt(enc_path.read_bytes()).decode("utf-8")
            except Exception as e:
                logger.warning("解密 skill %s 失败: %s", stem, e)
        if _cache:
            print(f"[skill_store] Decrypted {len(_cache)} skills from .enc files")
    except ImportError:
        logger.debug("cryptography 未安装，跳过加密 skill 解密")
    except Exception as e:
        logger.warning("skill 解密初始化失败: %s", e)

    _initialized = True


def get_skill(name: str) -> str | None:
    _init_cache()
    if _cache:
        if name in _cache:
            return _cache[name]
        parts = name.split("_", 1)
        if parts[0].isdigit():
            for k in _cache:
                if k.startswith(f"{parts[0]}_"):
                    return _cache[k]
        return None

    path = SKILL_DIR / f"{name}.md"
    if path.exists():
        return path.read_text(encoding="utf-8")
    parts = name.split("_", 1)
    if parts[0].isdigit():
        for f in SKILL_DIR.glob(f"{parts[0]}_*.md"):
            return f.read_text(encoding="utf-8")
    return None


def list_skills() -> list[str]:
    _init_cache()
    if _cache:
        return sorted(_cache.keys())
    return sorted(f.stem for f in SKILL_DIR.glob("*.md"))


def fuzzy_match(query: str) -> str | None:
    """Fuzzy match: find skill whose key contains the query string."""
    _init_cache()
    q = query.lower().replace(" ", "_")
    if _cache:
        for k in _cache:
            if q in k.lower():
                return _cache[k]
        return None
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
