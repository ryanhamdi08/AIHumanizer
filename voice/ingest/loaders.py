"""Load long-form documents into Document/Block structures (PLAN.md §3.1).

Supported: .docx, .md/.markdown, .txt, .pdf. Google Docs: export as .docx or .txt.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from voice.schema import Block, Document

SUPPORTED = {".docx", ".md", ".markdown", ".txt", ".pdf"}
REFERENCE_HEADINGS = re.compile(
    r"^\s*(references|bibliography|works cited|sources|citations|notes|endnotes|footnotes)\s*:?\s*$",
    re.I,
)


GENERIC_TITLES = {"word document", "document", "untitled", "untitled document", "microsoft word"}


def load_path(path: Path) -> list[Document]:
    """Load one file, or every supported file under a directory."""
    path = Path(path).expanduser()
    if path.is_dir():
        docs: list[Document] = []
        for p in sorted(path.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith((".", "~$")):
                docs.extend(load_path(p))
        return docs
    suffix = path.suffix.lower()
    if suffix == ".docx":
        blocks, title = _load_docx(path)
    elif suffix in {".md", ".markdown"}:
        blocks, title = _load_markdown(path.read_text(encoding="utf-8", errors="replace"))
    elif suffix == ".txt":
        blocks, title = _load_text(path.read_text(encoding="utf-8", errors="replace"))
    elif suffix == ".pdf":
        blocks, title = _load_pdf(path)
    else:
        raise ValueError(f"Unsupported file type: {path}")
    blocks = normalize_structure(blocks)
    doc_id = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:12]
    return [
        Document(
            id=doc_id,
            path=str(path),
            title=title if title and title.strip().lower() not in GENERIC_TITLES else path.stem,
            timestamp=datetime.fromtimestamp(path.stat().st_mtime),
            blocks=[b for b in blocks if b.text.strip()],
        )
    ]


def load_text(text: str, doc_id: str = "input", fmt: str = "md") -> Document:
    """Load a pasted string (used for rewrite input)."""
    blocks, title = _load_markdown(text) if fmt == "md" else _load_text(text)
    return Document(id=doc_id, title=title, blocks=normalize_structure(blocks))


# --- docx -------------------------------------------------------------------------------


def _load_docx(path: Path) -> tuple[list[Block], str]:
    import docx

    d = docx.Document(str(path))
    blocks: list[Block] = []
    title = (d.core_properties.title or "").strip()
    for para in d.paragraphs:
        text = _norm_ws(para.text)
        if not text:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        if style == "title":
            title = title or text
            blocks.append(Block(kind="heading", text=text, level=0))
        elif style.startswith("heading"):
            level = int(m.group()) if (m := re.search(r"\d+", style)) else 1
            blocks.append(Block(kind="heading", text=text, level=level))
        elif "quote" in style:
            blocks.append(Block(kind="quote", text=text))
        elif "list" in style or para._p.pPr is not None and para._p.pPr.numPr is not None:
            blocks.append(Block(kind="list", text=text))
        else:
            blocks.append(Block(kind="paragraph", text=text))
    for table in d.tables:
        rows = [" | ".join(_norm_ws(c.text) for c in r.cells) for r in table.rows]
        if rows:
            blocks.append(Block(kind="table", text="\n".join(rows)))
    return blocks, title


# --- markdown ---------------------------------------------------------------------------


def _load_markdown(raw: str) -> tuple[list[Block], str]:
    import frontmatter

    try:
        post = frontmatter.loads(raw)
        body, title = post.content, str(post.metadata.get("title", ""))
    except Exception:
        body, title = raw, ""
    blocks: list[Block] = []
    buf: list[str] = []
    kind = "paragraph"
    in_code = False

    def flush() -> None:
        nonlocal buf, kind
        if buf:
            text = "\n".join(buf) if kind in {"code", "table"} else _norm_ws(" ".join(buf))
            blocks.append(Block(kind=kind, text=text))
        buf, kind = [], "paragraph"

    for line in body.splitlines():
        s = line.strip()
        if s.startswith("```") or s.startswith("~~~"):
            if in_code:
                flush()
                in_code = False
            else:
                flush()
                in_code, kind = True, "code"
            continue
        if in_code:
            buf.append(line)
            continue
        if not s:
            flush()
            continue
        if m := re.match(r"^(#{1,6})\s+(.*)$", s):
            flush()
            text = m.group(2).strip().strip("#").strip()
            if not title and len(m.group(1)) == 1:
                title = text
            blocks.append(Block(kind="heading", text=text, level=len(m.group(1))))
            continue
        if s.startswith(">"):
            if kind != "quote":
                flush()
                kind = "quote"
            buf.append(s.lstrip("> ").strip())
            continue
        if re.match(r"^([-*+]|\d+[.)])\s+", s):
            flush()
            blocks.append(Block(kind="list", text=re.sub(r"^([-*+]|\d+[.)])\s+", "", s)))
            continue
        if s.startswith("|") and s.endswith("|"):
            if kind != "table":
                flush()
                kind = "table"
            buf.append(s)
            continue
        if kind in {"quote", "table"}:
            flush()
        buf.append(_strip_md_inline(s))
    flush()
    return blocks, title


def _strip_md_inline(s: str) -> str:
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)  # images
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", s)  # links -> text
    s = re.sub(r"(\*\*|__)(.+?)\1", r"\2", s)  # bold
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", s)  # italics
    s = re.sub(r"(?<![\w_])_(?!\s)(.+?)(?<!\s)_(?![\w_])", r"\1", s)
    return s


# --- plain text -------------------------------------------------------------------------


def _load_text(raw: str) -> tuple[list[Block], str]:
    blocks: list[Block] = []
    title = ""
    for chunk in re.split(r"\n\s*\n", raw.replace("\r\n", "\n")):
        lines = [ln.strip() for ln in chunk.split("\n") if ln.strip()]
        if not lines:
            continue
        if all(re.match(r"^([-*•]|\d+[.)])\s+", ln) for ln in lines):
            for ln in lines:
                blocks.append(Block(kind="list", text=re.sub(r"^([-*•]|\d+[.)])\s+", "", ln)))
            continue
        text = _norm_ws(" ".join(lines))
        if _looks_like_heading(text):
            title = title or text
            blocks.append(Block(kind="heading", text=text, level=0))
        else:
            blocks.append(Block(kind="paragraph", text=text))
    return blocks, title


def _looks_like_heading(text: str) -> bool:
    words = text.split()
    return (
        0 < len(words) <= 12
        and not re.search(r"[.!?,;:]$", text)
        and (text.istitle() or text.isupper() or len(words) <= 6)
    )


# --- pdf --------------------------------------------------------------------------------


def _load_pdf(path: Path) -> tuple[list[Block], str]:
    import pdfplumber

    pages: list[list[str]] = []
    with pdfplumber.open(str(path)) as pdf:
        title = str((pdf.metadata or {}).get("Title", "") or "")
        for page in pdf.pages:
            text = page.extract_text() or ""
            pages.append([ln.rstrip() for ln in text.split("\n")])
    if not any(any(ln.strip() for ln in p) for p in pages):
        raise ValueError(f"{path} has no extractable text (scanned PDF?). OCR is not supported in v1.")

    # Lines repeated on many pages are running headers/footers.
    counts = Counter(_norm_ws(ln) for p in pages for ln in {*p[:3], *p[-3:]} if ln.strip())
    repeated = {ln for ln, c in counts.items() if len(pages) >= 3 and c >= 0.5 * len(pages)}
    lines: list[str] = []
    for p in pages:
        for ln in p:
            n = _norm_ws(ln)
            if not n or n in repeated or re.fullmatch(r"(page\s*)?\d+(\s*of\s*\d+)?", n, re.I):
                continue
            lines.append(n)

    # Rejoin lines into paragraphs: a short line ending in terminal punctuation closes one.
    lengths = sorted(len(ln) for ln in lines) or [80]
    typical = lengths[len(lengths) // 2]
    blocks: list[Block] = []
    buf = ""
    for ln in lines:
        if _looks_like_heading(ln) and not buf:
            blocks.append(Block(kind="heading", text=ln, level=0))
            continue
        if buf.endswith("-") and not buf.endswith(" -"):
            buf = buf[:-1] + ln  # de-hyphenate line breaks
        else:
            buf = f"{buf} {ln}".strip()
        if len(ln) < 0.75 * typical and re.search(r"[.!?:\"”)]$", ln):
            blocks.append(Block(kind="paragraph", text=buf))
            buf = ""
    if buf:
        blocks.append(Block(kind="paragraph", text=buf))
    return blocks, title


# --- shared -----------------------------------------------------------------------------

_SENTENCE_END = re.compile(r"[.!?…:;\"”’')\]]$")


def demote_fragments(blocks: list[Block], max_words: int = 10) -> list[Block]:
    """Short lines with no sentence-ending punctuation are not prose: essay header lines (name,
    professor, course, date), unstyled titles, section labels. Mark them as level-0 headings so
    they are kept verbatim and never counted as sentences in the profile."""
    out = []
    for b in blocks:
        t = b.text.strip()
        if b.kind == "paragraph" and len(t.split()) <= max_words and not _SENTENCE_END.search(t):
            b = b.model_copy(update={"kind": "heading", "level": 0})
        out.append(b)
    return out


def demote_titles(blocks: list[Block], max_words: int = 12, prose_words: int = 30, lead: int = 8) -> list[Block]:
    """Short paragraphs among the first few blocks, before the first real paragraph, are titles or
    header lines even when they end in punctuation ("AI in Education, a Blessing or a Burden?").
    Only applies when a real paragraph (prose_words+) follows; short-paragraph documents are left alone."""
    first_prose = next((i for i, b in enumerate(blocks)
                        if b.kind == "paragraph" and len(b.text.split()) >= prose_words), None)
    if first_prose is None or first_prose > lead:
        return blocks
    return [b.model_copy(update={"kind": "heading", "level": 0})
            if i < first_prose and b.kind == "paragraph" and len(b.text.split()) <= max_words else b
            for i, b in enumerate(blocks)]


# One bibliography entry: "Klein, Alyson. “Title.” ..." or "Org Name. “Title.” ...", with a quoted
# title, a URL, a DOI, or "Accessed".
_BIB_ENTRY = re.compile(
    r"^(?:[A-Z][\w'’\-]+,\s+[A-Z][\w.'’\- ]*?\.|[A-Z][\w.&'’\- ]{2,60}?\.)\s"
    r".*(?:[“\"][^”\"]{3,}[”\"]|https?://|\bdoi\b|\bAccessed\b)",
    re.S,
)


def mark_trailing_bibliography(blocks: list[Block]) -> list[Block]:
    """Paragraphs at the very end that look like bibliography entries become references, for
    documents whose "Works Cited" heading was lost."""
    out = list(blocks)
    i = len(out) - 1
    while i >= 0 and out[i].kind in ("paragraph", "references"):
        b = out[i]
        if b.kind == "paragraph":
            if len(b.text.split()) > 80 or not _BIB_ENTRY.match(b.text.strip()):
                break
            out[i] = b.model_copy(update={"kind": "references"})
        i -= 1
    return out


def normalize_structure(blocks: list[Block]) -> list[Block]:
    """All structure heuristics, in order. Safe to re-run on stored documents."""
    blocks = demote_fragments(blocks)
    blocks = demote_titles(blocks)
    blocks = mark_reference_sections(blocks)
    return mark_trailing_bibliography(blocks)


def mark_reference_sections(blocks: list[Block]) -> list[Block]:
    """Blocks under a 'References'/'Bibliography' heading become kind='references'."""
    out: list[Block] = []
    in_refs, ref_level = False, 0
    for b in blocks:
        if b.kind == "heading":
            if REFERENCE_HEADINGS.match(b.text):
                in_refs, ref_level = True, b.level
                out.append(b)
                continue
            if in_refs and b.level <= ref_level:
                in_refs = False
        if in_refs and b.kind != "heading":
            b = b.model_copy(update={"kind": "references"})
        out.append(b)
    return out


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace(" ", " ")).strip()
