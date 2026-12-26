"""Pre-publish & CI compliance gate for USD Composer (works with or without `.git/`).

Enforces:
  1. Publishable tree size < 10 MB and zero single files > 5 MB.
  2. Zero compiled binaries or prohibited assets in publishable files
     (*.dll, *.pyd, *.pyd.old, *.so, *.exe, *.dds, *.ptx, *.optixir, *.fatbin,
      *.cubin, *.lib, *.exp, *.pdb, *.ilk, *.obj).
  3. Zero personal / local machine paths (e.g., local user profile or drive
     workspaces, or external showcase folders) in publishable code, tests, docs,
     scripts, or README (with explicit narrow allowlists for isolated mock test
     literals and local AI safety-rule notices).
  4. 100% custom Qt-clean SVG hygiene (zero Houdini/SideFX/Karma icons or tags).
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple


_REPO_ROOT = Path(__file__).resolve().parent.parent

MAX_TOTAL_BYTES = 10 * 1024 * 1024
MAX_FILE_BYTES = 5 * 1024 * 1024

_FORBIDDEN_BINARY_EXTS = {
    ".dll",
    ".pyd",
    ".pyd.old",
    ".so",
    ".exe",
    ".dds",
    ".ptx",
    ".optixir",
    ".fatbin",
    ".cubin",
    ".lib",
    ".exp",
    ".pdb",
    ".ilk",
    ".obj",
}

_TEXT_SCAN_EXTS = {
    ".py",
    ".pyi",
    ".cpp",
    ".cc",
    ".c",
    ".hpp",
    ".h",
    ".cu",
    ".cuh",
    ".cmake",
    ".txt",
    ".md",
    ".usda",
    ".bat",
    ".ps1",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".glsl",
    ".frag",
    ".vert",
    ".comp",
    ".patch",
}

_PERSONAL_USER_RE = re.compile(r"C:[\\/]Users[\\/]istva", re.IGNORECASE)
_LOCAL_WORK_RE = re.compile(r"(S:[\\/]WORK\b|DavinciWorkshop)", re.IGNORECASE)

_ALLOW_MOCK_PATH_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "tests/test_standalone_isolation.py": (r"S:\WORK\Omniverse\fake_sys",),
    "scripts/ci_guard.py": (
        "_PERSONAL_USER_RE",
        "_LOCAL_WORK_RE",
        "_ALLOW_MOCK_PATH_PATTERNS",
        "DavinciWorkshop",
        r"S:\WORK",
    ),
    "AGENTS.md": (
        "S:\\WORK\\DavinciWorkshop_USD\\",
        "S:\\WORK\\...",
    ),
    "GUIDE.md": (
        "S:\\WORK\\DavinciWorkshop_USD\\",
    ),
    ".agents/skills/build-and-test-isolated/SKILL.md": (
        "s:\\WORK\\USDComposer",
        "S:\\WORK\\DavinciWorkshop_USD\\",
        "S:\\WORK\\",
    ),
    ".agents/skills/omniverse-audit-and-github-prep/SKILL.md": (
        "S:\\WORK\\",
    ),
}

_FORBIDDEN_SVG_TOKENS = (
    "<filter",
    "<feDropShadow",
    "<feGaussianBlur",
    "<mask",
    "<style",
    "currentColor",
    "<linearGradient",
    "<radialGradient",
    "xmlns:inkscape",
    "xmlns:sodipodi",
    "xmlns:serif",
    "inkscape:",
    "sodipodi:",
    "adobe",
    "sketch",
    "affinity",
    "xmlid_",
    "houdini",
    "karma",
)


class _GitIgnoreMatcher:
    """Minimal ordered `.gitignore` matcher operating on POSIX relative paths."""

    def __init__(self, gitignore_path: Path) -> None:
        self.rules: List[Tuple[bool, bool, str]] = []  # (negated, dir_only, pattern)
        if not gitignore_path.is_file():
            return
        for raw in gitignore_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            neg = False
            if line.startswith("!"):
                neg = True
                line = line[1:].strip()
            dir_only = line.endswith("/")
            pat = line.rstrip("/")
            if pat.startswith("/"):
                pat = pat[1:]
            self.rules.append((neg, dir_only, pat))

    @staticmethod
    def _matches(rel_posix: str, is_dir: bool, dir_only: bool, pat: str) -> bool:
        if dir_only and not is_dir:
            # Directory rule ignores the directory itself (checked at directory walk time)
            parts = rel_posix.split("/")
            return any(fnmatch.fnmatchcase(seg, pat) for seg in parts[:-1]) or (
                rel_posix == pat or rel_posix.startswith(pat + "/")
            )
        if pat.startswith("**/"):
            tail = pat[3:]
            name = rel_posix.rsplit("/", 1)[-1]
            return fnmatch.fnmatchcase(rel_posix, pat) or fnmatch.fnmatchcase(name, tail)
        if "/" in pat:
            return fnmatch.fnmatchcase(rel_posix, pat)
        name = rel_posix.rsplit("/", 1)[-1]
        return fnmatch.fnmatchcase(name, pat) or fnmatch.fnmatchcase(rel_posix, pat)

    def is_ignored(self, rel_posix: str, is_dir: bool) -> bool:
        ignored = False
        for neg, dir_only, pat in self.rules:
            if self._matches(rel_posix, is_dir=is_dir, dir_only=dir_only, pat=pat):
                ignored = not neg
        return ignored


def collect_publishable_files(repo_root: Path) -> List[Path]:
    matcher = _GitIgnoreMatcher(repo_root / ".gitignore")
    kept: List[Path] = []

    for cur_dir, dirnames, filenames in os.walk(repo_root):
        cur_path = Path(cur_dir)
        # Never walk `.git`
        pruned: List[str] = []
        for d in sorted(dirnames):
            if d == ".git":
                continue
            rel_d = (cur_path / d).relative_to(repo_root).as_posix()
            # Keep walking `assets` or negated parent dirs when sub-paths are allowlisted
            has_neg_child = any(
                neg and (pat == rel_d or pat.startswith(rel_d + "/"))
                for neg, _, pat in matcher.rules
            )
            if matcher.is_ignored(rel_d, is_dir=True) and not has_neg_child:
                continue
            pruned.append(d)
        dirnames[:] = pruned

        for fn in sorted(filenames):
            fp = cur_path / fn
            rel_f = fp.relative_to(repo_root).as_posix()
            if matcher.is_ignored(rel_f, is_dir=False):
                continue
            kept.append(fp)

    return kept


def _line_is_allowlisted(rel_posix: str, line: str) -> bool:
    allow_tokens = _ALLOW_MOCK_PATH_PATTERNS.get(rel_posix, ())
    return any(tok in line for tok in allow_tokens)


def run_checks(repo_root: Path, list_files: bool = False) -> Tuple[int, List[str]]:
    files = collect_publishable_files(repo_root)
    violations: List[str] = []
    total_bytes = 0

    for fp in files:
        rel = fp.relative_to(repo_root).as_posix()
        size = fp.stat().st_size
        total_bytes += size

        if list_files:
            print(f"{size:10d}  {rel}")

        if size > MAX_FILE_BYTES:
            violations.append(f"FILE_TOO_LARGE (>5 MB): {rel} ({size / (1024 * 1024):.2f} MB)")

        low_name = fp.name.lower()
        if any(low_name.endswith(ext) for ext in _FORBIDDEN_BINARY_EXTS):
            violations.append(f"FORBIDDEN_BINARY: {rel}")
            continue

        ext = fp.suffix.lower()
        if ext == ".svg":
            if not rel.startswith("usd_composer/ui/resources/icons/"):
                violations.append(f"SVG_OUTSIDE_ICONS_ROOT: {rel}")
            if "houdini" in low_name or "karma" in low_name:
                violations.append(f"FORBIDDEN_SVG_FILENAME: {rel}")
            try:
                svg_text = fp.read_text(encoding="utf-8")
                ET.fromstring(svg_text)
                low_svg = svg_text.lower()
                for tok in _FORBIDDEN_SVG_TOKENS:
                    if tok.lower() in low_svg:
                        violations.append(f"FORBIDDEN_SVG_TOKEN ({tok}): {rel}")
                        break
            except Exception as exc:
                violations.append(f"INVALID_SVG_XML ({exc}): {rel}")
            continue

        if ext in _TEXT_SCAN_EXTS or fp.name in (".gitignore", "LICENSE"):
            try:
                text = fp.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                violations.append(f"UNREADABLE_TEXT ({exc}): {rel}")
                continue
            for idx, line in enumerate(text.splitlines(), start=1):
                if _PERSONAL_USER_RE.search(line):
                    if not _line_is_allowlisted(rel, line):
                        violations.append(f"PERSONAL_USER_PATH: {rel}:{idx}: {line.strip()}")
                elif _LOCAL_WORK_RE.search(line):
                    if not _line_is_allowlisted(rel, line):
                        violations.append(f"LOCAL_WORK_PATH: {rel}:{idx}: {line.strip()}")

    if total_bytes >= MAX_TOTAL_BYTES:
        violations.append(
            f"TOTAL_SIZE_EXCEEDS_10MB: {total_bytes / (1024 * 1024):.2f} MB >= 10.00 MB"
        )

    total_mb = total_bytes / (1024 * 1024)
    print(f"Publishable files : {len(files)}")
    print(f"Total GitHub size : {total_mb:.3f} MB ({total_bytes:,} bytes)")
    print(f"Violations        : {len(violations)}")
    for v in violations:
        print(f"  [FAIL] {v}")

    return (0 if not violations else 1), violations


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="USD Composer GitHub CI compliance guard")
    parser.add_argument("--list", action="store_true", help="List all publishable files and byte sizes")
    args = parser.parse_args(argv)
    rc, _ = run_checks(_REPO_ROOT, list_files=args.list)
    return rc


if __name__ == "__main__":
    sys.exit(main())
