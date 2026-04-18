from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SkillSpec:
    name: str
    description: str
    body: str


_front_matter = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def _parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    m = _front_matter.match(text)
    if not m:
        return {}, text
    fm = m.group(1)
    body = text[m.end() :]
    meta: dict[str, str] = {}
    for line in fm.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, body


def load_skill_dir(path: Path) -> list[SkillSpec]:
    out: list[SkillSpec] = []
    for f in sorted(path.glob("*.md")):
        raw = f.read_text(encoding="utf-8")
        meta, body = _parse_front_matter(raw)
        name = meta.get("name", f.stem)
        desc = meta.get("description", "")
        out.append(SkillSpec(name=name, description=desc, body=body.strip()))
    return out
