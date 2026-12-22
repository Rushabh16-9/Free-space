"""Reliable document-to-text converter for PDF, Excel, Word, and text files.

Converts referenced files (by full path OR natural-language filename/folder like
"SY ciricullam from downloads") into exact structured text before the planner runs,
so Freefall understands the full content first with lower token usage and 100% accuracy.
"""

from __future__ import annotations

import csv
import difflib
import io
import re
from pathlib import Path

SUPPORTED_EXTS = {
    ".pdf",
    ".xlsx",
    ".xlsm",
    ".docx",
    ".txt",
    ".md",
    ".csv",
    ".tsv",
    ".json",
    ".xml",
    ".yaml",
    ".yml",
    ".log",
    ".ini",
    ".toml",
    ".py",
    ".js",
    ".ts",
    ".html",
    ".css",
}

_EDIT_RE = re.compile(
    r"\b(edit|modify|update|change|replace|fix|insert|remove|delete|rewrite|correct)\b",
    re.I,
)

# Match quoted or unquoted Windows/POSIX file paths ending in a supported extension
_EXT_ALT = "|".join(re.escape(e.lstrip(".")) for e in sorted(SUPPORTED_EXTS))
_PATH_RE = re.compile(
    rf'(?:"([^"]+\.(?:{_EXT_ALT}))"|\'([^\']+\.(?:{_EXT_ALT}))\'|([A-Za-z]:\\[^\r\n"\']+?\.(?:{_EXT_ALT}))(?=\s|$|[,;)]))',
    re.I,
)

_STOP_WORDS = {
    "the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "from", "for", "with", "by", "as",
    "is", "are", "was", "were", "be", "that", "this", "it", "my", "me", "i", "you", "your", "please",
    "just", "tell", "till", "give", "make", "create", "open", "read", "edit", "write", "save", "file",
    "name", "names", "named", "based", "list", "all", "into", "excel", "word", "pdf", "txt", "document",
    "folder", "downloads", "download", "dowload", "dowloads", "desktop", "documents",
}

MAX_DOC_CHARS = 10_000


def _search_dirs_for(text: str) -> list[Path]:
    home = Path.home()
    low = (text or "").lower()
    dirs: list[Path] = []
    if any(w in low for w in ("download", "dowload")):
        dirs.append(home / "Downloads")
    if "desktop" in low:
        dirs.append(home / "Desktop")
    if "document" in low:
        dirs.append(home / "Documents")
    for candidate in (home / "Downloads", home / "Desktop", home / "Documents", Path.cwd()):
        if candidate not in dirs and candidate.is_dir():
            dirs.append(candidate)
    return [d for d in dirs if d.is_dir()]


def _query_tokens(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9]{2,}", (text or "").lower())
    return [w for w in words if w not in _STOP_WORDS]


def _fuzzy_find_files(text: str, already: set[str]) -> list[Path]:
    """Find files in Downloads/Desktop/Documents matching natural-language names in `text`."""
    tokens = _query_tokens(text)
    if not tokens:
        return []

    best: list[tuple[float, Path]] = []
    for folder in _search_dirs_for(text):
        try:
            entries = list(folder.iterdir())
        except OSError:
            continue
        for p in entries:
            if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXTS:
                continue
            key = str(p).lower()
            if key in already:
                continue
            stem_words = re.findall(r"[A-Za-z0-9]{2,}", p.stem.lower())
            if not stem_words:
                continue
            # Score how well the query tokens match this filename's words
            matched = 0.0
            for sw in stem_words:
                best_tok = max(
                    (
                        1.0 if sw == tw else (0.85 if sw in tw or tw in sw else difflib.SequenceMatcher(None, sw, tw).ratio())
                        for tw in tokens
                    ),
                    default=0.0,
                )
                if best_tok >= 0.72:
                    matched += best_tok
            coverage = matched / len(stem_words)
            # Require strong match on the filename (e.g. "SY ciricullam" -> "SY ciricullam.pdf")
            if matched >= 1.5 and coverage >= 0.65:
                best.append((coverage + matched * 0.1, p))

    best.sort(key=lambda item: item[0], reverse=True)
    return [p for _, p in best[:2]]


def find_document_paths(text: str) -> list[Path]:
    """Return existing supported file paths mentioned explicitly or by name in `text`."""
    found: list[Path] = []
    seen: set[str] = set()
    for m in _PATH_RE.finditer(text or ""):
        raw = next((g for g in m.groups() if g), "").strip()
        if not raw:
            continue
        p = Path(raw)
        key = str(p).lower()
        if key in seen:
            continue
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            seen.add(key)
            found.append(p)
    if not found:
        for p in _fuzzy_find_files(text, seen):
            seen.add(str(p).lower())
            found.append(p)
    return found


def is_edit_request(text: str) -> bool:
    """True when the user task asks to edit or modify a file."""
    return bool(_EDIT_RE.search(text or ""))


def _compact_pdf_page(text: str) -> str:
    """Collapse wide table padding spaces without losing columns or line order."""
    lines: list[str] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        lines.append(re.sub(r"[ \t]{2,}", " | ", stripped))
    return "\n".join(lines)


def convert_pdf(path: Path, *, query: str = "") -> str:
    """Extract exact page-by-page text from a PDF using PyMuPDF.

    Collapses redundant table spacing so multi-column pages fit cleanly, and if
    a large PDF exceeds MAX_DOC_CHARS, selects the cover page + highest-relevance
    pages matching `query`.
    """
    import pymupdf

    pages: list[tuple[int, str]] = []
    with pymupdf.open(str(path)) as doc:
        for idx, page in enumerate(doc, 1):
            page_text = _compact_pdf_page(page.get_text("text", sort=True))
            pages.append((idx, page_text or "(empty)"))

    full_parts = [f"--- Page {idx} ---\n{txt}" for idx, txt in pages]
    full_text = "\n\n".join(full_parts)
    if len(full_text) <= MAX_DOC_CHARS or not query:
        return full_text

    # Large PDF: rank pages by query keyword hits (e.g. "sem", "iii", "subject")
    q_tokens = _query_tokens(query)
    if not q_tokens:
        return full_text

    scored: list[tuple[int, int]] = []
    for idx, txt in pages:
        low = txt.lower()
        hits = sum(low.count(t) > 0 for t in q_tokens)
        if "sem" in q_tokens and ("semester" in low or "sem " in low or "sem-" in low):
            hits += 2
        if "iii" in q_tokens and ("semester iii" in low or "sem iii" in low or "sem-iii" in low or "semester - iii" in low):
            hits += 4
        # Strongly prioritize summary / Program Structure / TOC pages where all subjects are listed together
        if any(k in low for k in ("program structure", "table of contents", "credit distribution", "course structure")):
            hits += 10
        if "sr. no" in low and "course title" in low:
            hits += 6
        if idx <= 15:
            hits += 1
        scored.append((hits, idx))

    selected: set[int] = {1}
    for hits, idx in sorted(scored, key=lambda x: (-x[0], x[1])):
        if hits <= 1 and len(selected) >= 4:
            break
        selected.add(idx)
        chosen_text = "\n\n".join(f"--- Page {i} ---\n{pages[i - 1][1]}" for i in sorted(selected))
        if len(chosen_text) >= MAX_DOC_CHARS - 800:
            break

    return "\n\n".join(f"--- Page {i} ---\n{pages[i - 1][1]}" for i in sorted(selected))


def convert_excel(path: Path) -> str:
    """Extract exact sheet-by-sheet cell values (and formulas if uncached) from Excel."""
    import openpyxl

    wb_val = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    wb_raw = openpyxl.load_workbook(str(path), data_only=False, read_only=True)
    sheets_out: list[str] = []
    try:
        for name in wb_val.sheetnames:
            ws_v = wb_val[name]
            ws_r = wb_raw[name]
            rows_out: list[str] = [f"--- Sheet: {name} ---"]
            for r_idx, (row_v, row_r) in enumerate(zip(ws_v.iter_rows(), ws_r.iter_rows()), 1):
                cells: list[str] = []
                for c_idx, (cv, cr) in enumerate(zip(row_v, row_r), 1):
                    val = cv.value if cv.value is not None else cr.value
                    if val is not None and str(val).strip() != "":
                        col_letter = openpyxl.utils.get_column_letter(c_idx)
                        cells.append(f"{col_letter}{r_idx}={val}")
                if cells:
                    rows_out.append(f"Row {r_idx}: " + " | ".join(cells))
            if len(rows_out) == 1:
                rows_out.append("(empty sheet)")
            sheets_out.append("\n".join(rows_out))
    finally:
        wb_val.close()
        wb_raw.close()
    return "\n\n".join(sheets_out)


def convert_word(path: Path) -> str:
    """Extract exact paragraphs and tables in document order from a .docx file."""
    import docx
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(path))
    blocks: list[str] = []
    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            txt = Paragraph(child, document).text.strip()
            if txt:
                blocks.append(txt)
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, document)
            t_rows: list[str] = []
            for row in tbl.rows:
                t_rows.append(" | ".join(cell.text.strip().replace("\n", " ") for cell in row.cells))
            if t_rows:
                blocks.append("[Table]\n" + "\n".join(t_rows))
    return "\n\n".join(blocks)


def convert_text_file(path: Path, *, numbered: bool = False) -> str:
    """Read exact UTF-8 text (with optional 1-based line numbers for editing)."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() in {".csv", ".tsv"} and not numbered:
        delim = "\t" if path.suffix.lower() == ".tsv" else ","
        reader = csv.reader(io.StringIO(raw), delimiter=delim)
        return "\n".join(f"Row {i}: " + " | ".join(r) for i, r in enumerate(reader, 1))
    if numbered:
        return "\n".join(f"{i}: {line}" for i, line in enumerate(raw.splitlines(), 1))
    return raw


def convert_file_to_text(path: Path, *, for_edit: bool = False, query: str = "") -> str:
    """Convert any supported document (PDF, Excel, Word, text) to exact text."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        text = convert_pdf(path, query=query)
    elif ext in {".xlsx", ".xlsm"}:
        text = convert_excel(path)
    elif ext == ".docx":
        text = convert_word(path)
    else:
        text = convert_text_file(path, numbered=for_edit)

    if len(text) > MAX_DOC_CHARS:
        text = text[:MAX_DOC_CHARS] + f"\n... [truncated at {MAX_DOC_CHARS} chars of {len(text)} total]"
    return text


def build_document_hints(task: str) -> list[str]:
    """Convert all supported files referenced in `task` into model context hints."""
    paths = find_document_paths(task)
    if not paths:
        return []
    editing = is_edit_request(task)
    hints: list[str] = []
    for p in paths:
        try:
            content = convert_file_to_text(p, for_edit=editing, query=task)
        except Exception as exc:
            hints.append(f"Document {p.name} ({p}) could not be converted: {exc}")
            continue
        mode_note = (
            "EDIT MODE: Read and understand the exact extracted content below first, then apply only "
            "the requested edit cleanly without wasting turns re-reading the file."
            if editing
            else "READ MODE: Exact text extracted from the file is below. Do NOT scroll or re-read on screen. "
            "Reply in ONE turn using single-line commands ONLY (use \\n inside quotes, NEVER raw newlines): "
            'say "your full answer with \\n" then done "summary".'
        )
        hints.append(f"Converted document [{p.name}] ({p}):\n{mode_note}\n{content}")
    return hints
