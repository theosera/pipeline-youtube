#!/usr/bin/env python3
"""Dry-run remediation planner for concealment in youtube-pipeline note names.

Walks a LOCAL Obsidian vault's youtube-pipeline output
(``Permanent Note/08_YouTube学習``), reuses ``pipeline_youtube.services``
(the same detector + naming rules as the write-time defense) to find
invisible / homoglyph concealment in each note's filename and its frontmatter
``title:`` field, and prints a remediation plan:

  * **invisible chars** (zero-width, bidi, RLO, ...) -> a concrete rename
    proposal ``<old> -> <cleaned>`` (safe auto-fix: just strip the invisibles);
  * **renames of notes that contain a template token** (``<%``) -> reported for
    HUMAN review only, never auto-renamed (a rename must not start a template);
  * **mixed-script homoglyph tokens** -> reported for HUMAN review only, never
    auto-renamed (a legitimately Cyrillic/Greek title must not be corrupted);
  * every ``[[wikilink]]`` / ``![[embed]]`` elsewhere in the vault that points
    at a to-be-renamed note, so the operator knows exactly what would break.

DRY-RUN by default — it renames nothing and writes nothing. Pass ``--apply`` to
perform the renames (collision-safe ``-2``/``-3`` suffixing) and rewrite the
reported wikilink references in place.

Why local: the vault MCP connector exposes create/update but not rename/move,
so filename remediation cannot run through it — this script operates directly
on the vault on disk. Point ``--vault`` at your vault root.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

# Make the package importable when run from the repo root or elsewhere.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pipeline_youtube.services.confusables import (  # noqa: E402
    analyze_filename_text,
    strip_invisibles,
)
from pipeline_youtube.services.obsidian import (  # noqa: E402
    read_frontmatter_field,
    resolve_unique_path,
)

# youtube-pipeline output root (mirrors pipeline.LEARNING_BASE). Scope is limited
# to this subtree — the remediation never touches the rest of the vault.
_LEARNING_BASE = "Permanent Note/08_YouTube学習"
# Match [[target]], [[target|alias]], [[target#anchor]] and the ![[...]] embed
# form. A single `]` may appear inside the target because
# ``sanitize_title_for_filename`` keeps brackets (common in YouTube titles like
# ``[LLM] Agent Teams``). Consume `]` only when it is not the start of the
# ``]]`` terminator — same rule as ``services.confusables._WIKILINK_RE``.
# Groups: (1) ``[[`` / ``![[`` prefix, (2) inner body, (3) closing ``]]``.
_WIKILINK_RE = re.compile(r"(!?\[\[)((?:[^\]\n]|\](?!\]))+)(\]\])")


@dataclass(frozen=True)
class RenamePlan:
    path: Path
    old_stem: str
    new_stem: str
    invisible_code_points: tuple[str, ...]
    manual_review: bool = False


@dataclass(frozen=True)
class HomoglyphFlag:
    path: Path
    field: str  # "filename" or "title"
    tokens: tuple[str, ...]


def _removed_code_points(raw: str, cleaned: str) -> tuple[str, ...]:
    """The U+XXXX code points strip_invisibles removed from ``raw`` (in order)."""
    cursor = 0
    removed: list[str] = []
    for ch in raw:
        if cursor < len(cleaned) and cleaned[cursor] == ch:
            cursor += 1
        else:
            removed.append(f"U+{ord(ch):04X}")
    return tuple(removed)


def _has_template_token(path: Path) -> bool:
    """True when the note contains ``<%``, or cannot be read to rule it out."""
    try:
        return b"<%" in path.read_bytes()
    except OSError:
        return True


def _mark_manual_review(plans: list[RenamePlan]) -> list[RenamePlan]:
    """Mark the renames a human has to make.

    Links name a note by its stem, so notes that share a stem are renamed
    together or not at all.
    """
    held = {p.old_stem for p in plans if "<%" in p.new_stem or _has_template_token(p.path)}
    return [replace(p, manual_review=p.old_stem in held) for p in plans]


def scan(vault_root: Path) -> tuple[list[RenamePlan], list[HomoglyphFlag]]:
    """Scan youtube-pipeline notes; return (rename plans, homoglyph flags)."""
    base = vault_root / _LEARNING_BASE
    plans: list[RenamePlan] = []
    homoglyphs: list[HomoglyphFlag] = []
    if not base.exists():
        return plans, homoglyphs

    for md in sorted(base.rglob("*.md")):
        stem = md.stem
        cleaned_stem, removed = strip_invisibles(stem)
        if removed and cleaned_stem != stem:
            plans.append(
                RenamePlan(
                    path=md,
                    old_stem=stem,
                    new_stem=cleaned_stem,
                    invisible_code_points=_removed_code_points(stem, cleaned_stem),
                )
            )
        # Mixed-script detection on the filename and the frontmatter title.
        for field, value in (
            ("filename", stem),
            ("title", read_frontmatter_field(md, "title") or ""),
        ):
            report = analyze_filename_text(value)
            if report.mixed_script_tokens:
                homoglyphs.append(
                    HomoglyphFlag(path=md, field=field, tokens=report.mixed_script_tokens)
                )
    return _mark_manual_review(plans), homoglyphs


def _wikilink_stem(inner: str) -> str:
    """Return the note stem from a wikilink/embed inner body.

    Strips a trailing ``|alias`` and a ``#fragment``, mirroring how Obsidian
    resolves the target path while leaving those suffixes in place for rewrite.
    """
    target = inner.partition("|")[0]
    return target.split("#", 1)[0].strip()


def find_wikilink_refs(vault_root: Path, stems: set[str]) -> dict[Path, list[str]]:
    """Return {md_path: [referencing lines]} for links whose target is in stems."""
    refs: dict[Path, list[str]] = {}
    if not stems:
        return refs
    for md in sorted(vault_root.rglob("*.md")):
        try:
            text = md.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        hits: list[str] = []
        for m in _WIKILINK_RE.finditer(text):
            if _wikilink_stem(m.group(2)) in stems:
                hits.append(m.group(0))
        if hits:
            refs[md] = hits
    return refs


def rewrite_wikilink_targets(text: str, renamed: dict[str, str]) -> str:
    """Rewrite ``[[old]]`` / ``![[old]]`` link targets to their renamed stems.

    Replaces only the stem *component* of each link — never the ``[[`` / ``![[``
    prefix — so a target string that also occurs in the prefix (e.g. a note named
    ``!``) cannot corrupt the link syntax. ``|alias`` and ``#anchor`` suffixes are
    preserved. Targets may contain a single ``]`` (bracketed YouTube titles).
    Unrenamed targets pass through unchanged.
    """

    def _sub(m: re.Match[str]) -> str:
        prefix, inner, closer = m.group(1), m.group(2), m.group(3)
        target_part, pipe, alias = inner.partition("|")
        stem, hash_sep, fragment = target_part.partition("#")
        stem_key = stem.strip()
        new = renamed.get(stem_key)
        if not new:
            return m.group(0)
        # Preserve any surrounding whitespace in the stem slot.
        new_stem = stem.replace(stem_key, new, 1) if stem_key in stem else new
        return f"{prefix}{new_stem}{hash_sep}{fragment}{pipe}{alias}{closer}"

    return _WIKILINK_RE.sub(_sub, text)


def _visible(text: str) -> str:
    """``text`` for printing, with its hidden characters written as escapes."""
    # U+3000, the full-width space of Japanese titles, does not count as printable.
    return "".join(
        c if c.isprintable() or c == "\u3000" else c.encode("unicode_escape").decode("ascii")
        for c in text
    )


def _rel(vault_root: Path, p: Path) -> str:
    try:
        return _visible(str(p.relative_to(vault_root)))
    except ValueError:
        return _visible(str(p))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vault", required=True, type=Path, help="Obsidian vault root")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually rename files and rewrite wikilinks (default: dry-run).",
    )
    args = parser.parse_args(argv)

    vault_root = args.vault.expanduser().resolve()
    if not vault_root.is_dir():
        print(f"error: vault root not found: {vault_root}", file=sys.stderr)
        return 2

    found, homoglyphs = scan(vault_root)
    plans = [p for p in found if not p.manual_review]
    manual = [p for p in found if p.manual_review]
    old_stems = {p.old_stem for p in plans}
    refs = find_wikilink_refs(vault_root, old_stems)

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"# youtube-pipeline concealment remediation ({mode})")
    print(f"# vault: {vault_root}")
    print(f"# scope: {_LEARNING_BASE}\n")

    print(f"## invisible-char renames ({len(plans)})")
    for p in plans:
        print(f"- {_rel(vault_root, p.path)}")
        print(f"    strip {list(p.invisible_code_points)}  ->  {_visible(p.new_stem)}.md")

    print(f"\n## renames of notes with template tokens — MANUAL review ({len(manual)})")
    for p in manual:
        print(f"- {_rel(vault_root, p.path)}")
        print(f"    strip {list(p.invisible_code_points)}  ->  {_visible(p.new_stem)}.md")

    print(f"\n## mixed-script homoglyphs — MANUAL review, not auto-renamed ({len(homoglyphs)})")
    for h in homoglyphs:
        print(f"- [{h.field}] {_rel(vault_root, h.path)}  tokens={list(h.tokens)}")

    ref_count = sum(len(v) for v in refs.values())
    print(f"\n## wikilink references to renamed notes ({ref_count} in {len(refs)} files)")
    for md, hits in refs.items():
        print(f"- {_rel(vault_root, md)}: {hits}")

    if not args.apply:
        print("\n[dry-run] nothing changed. Re-run with --apply to rename + rewrite.")
        return 0

    # --apply: rename each file (collision-safe) and rewrite wikilink targets.
    renamed: dict[str, str] = {}
    renamed_paths: dict[Path, Path] = {}
    for p in plans:
        dest = resolve_unique_path(p.path.parent, p.new_stem, p.path.suffix)
        p.path.rename(dest)
        renamed[p.old_stem] = dest.stem
        renamed_paths[p.path] = dest
        print(f"[renamed] {_rel(vault_root, p.path)} -> {_visible(dest.name)}")

    for md, _hits in refs.items():
        # A referencing note can itself be one of the files renamed above.
        # Follow its destination instead of reopening the now-stale source path.
        current_md = renamed_paths.get(md, md)
        # Bytes that are not UTF-8 go back as they were.
        text = current_md.read_text(encoding="utf-8", errors="surrogateescape")
        current_md.write_text(
            rewrite_wikilink_targets(text, renamed), encoding="utf-8", errors="surrogateescape"
        )
        print(f"[rewrote links] {_rel(vault_root, current_md)}")

    print(f"\n[apply] {len(plans)} renamed, {len(refs)} files re-linked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
