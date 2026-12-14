"""Turn uploaded files into markdown text so the existing chunker can index them."""

import csv
import io
import json
import zipfile
from itertools import zip_longest
from pathlib import PurePath

import pypdfium2 as pdfium
from markitdown import MarkItDown

TEXT_EXTENSIONS = {".md", ".txt"}
CODE_EXTENSIONS = {".json": "json", ".yaml": "yaml", ".yml": "yaml"}
MARKITDOWN_EXTENSIONS = {".docx", ".pptx", ".xlsx", ".html", ".htm"}
SUPPORTED_EXTENSIONS = (
    TEXT_EXTENSIONS | set(CODE_EXTENSIONS) | MARKITDOWN_EXTENSIONS | {".csv", ".pdf"}
)

OFFICE_ZIP_EXTENSIONS = {".docx", ".pptx", ".xlsx"}
MAX_UNZIPPED_BYTES = 100_000_000
MAX_PDF_PAGES = 1000
# A PDF page is cut into paragraphs of about this many characters, so chunks stay small (PDF text has no blank lines).
PDF_PARAGRAPH_CHARS = 400

_converter = MarkItDown(enable_plugins=False)


class ExtractionError(ValueError):
    """Raised when a file cannot be turned into text; the message is safe to show users."""


def extract_text(filename: str, data: bytes) -> str:
    """Return the markdown text of an uploaded file.

    Raises ExtractionError for unsupported, corrupt, protected or text-less files.
    """
    ext = PurePath(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ExtractionError(
            "Unsupported file type. Supported: "
            + ", ".join(sorted(SUPPORTED_EXTENSIONS))
            + "."
        )

    if ext in TEXT_EXTENSIONS:
        text = _decode(data)
    elif ext in CODE_EXTENSIONS:
        text = _as_code_block(ext, _decode(data))
    elif ext == ".csv":
        text = _csv_to_markdown(_decode(data))
    elif ext == ".pdf":
        text = _pdf_to_markdown(data)
    else:
        text = _convert_with_markitdown(ext, data)

    if not text.strip():
        hint = " Scanned PDFs need OCR, which is not supported." if ext == ".pdf" else ""
        raise ExtractionError("No text could be extracted." + hint)
    return text


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ExtractionError("File must be UTF-8 encoded text.") from None


def _as_code_block(ext: str, text: str) -> str:
    """Wrap JSON/YAML in a fenced block; JSON is validated and re-indented first."""
    if not text.strip():
        return ""
    if ext == ".json":
        try:
            text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except ValueError:
            raise ExtractionError("File is not valid JSON.") from None
    return f"```{CODE_EXTENSIONS[ext]}\n{text.strip()}\n```"


def _csv_to_markdown(text: str) -> str:
    """Render each row as `column: value` lines so every row is self-describing when chunked."""
    if not text.strip():
        return ""
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.reader(io.StringIO(text), dialect))
    header, body = rows[0], rows[1:]
    blocks = []
    for number, row in enumerate(body, start=1):
        lines = [
            f"{name or f'column {index}'}: {value}"
            for index, (name, value) in enumerate(zip_longest(header, row, fillvalue=""), start=1)
            if value.strip()
        ]
        if lines:
            blocks.append(f"## Row {number}\n" + "\n".join(lines))
    return "# CSV data\n\n" + "\n\n".join(blocks) if blocks else ""


def _pdf_to_markdown(data: bytes) -> str:
    """Read a PDF page by page and start each page with `## Page N`, so citations show the page number."""
    if not data.lstrip().startswith(b"%PDF-"):
        raise ExtractionError("File is not a valid PDF.")
    try:
        pdf = pdfium.PdfDocument(data)
    except Exception:
        raise ExtractionError(
            "Could not read this file. It may be corrupt or password-protected."
        ) from None
    try:
        if len(pdf) > MAX_PDF_PAGES:
            raise ExtractionError(f"PDF has too many pages (limit {MAX_PDF_PAGES}).")
        sections = []
        for number in range(len(pdf)):
            page = pdf[number]
            textpage = page.get_textpage()
            try:
                text = textpage.get_text_range()
            finally:
                textpage.close()
                page.close()
            body = _paragraphs(text)
            if body:
                sections.append(f"## Page {number + 1}\n\n{body}")
        return "\n\n".join(sections)
    except ExtractionError:
        raise
    except Exception:
        raise ExtractionError("Could not read this file. It may be corrupt.") from None
    finally:
        pdf.close()


def _paragraphs(text: str) -> str:
    """Group the lines of one PDF page into paragraphs: a blank line or about PDF_PARAGRAPH_CHARS characters ends one."""
    paragraphs, current, size = [], [], 0
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = line.rstrip()
        if not line.strip():
            if current:
                paragraphs.append("\n".join(current))
                current, size = [], 0
            continue
        current.append(line)
        size += len(line)
        if size >= PDF_PARAGRAPH_CHARS:
            paragraphs.append("\n".join(current))
            current, size = [], 0
    if current:
        paragraphs.append("\n".join(current))
    return "\n\n".join(paragraphs)


def _check_zip_size(data: bytes) -> None:
    """Reject Office files that expand to an unreasonable size (zip bombs)."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            total = sum(info.file_size for info in archive.infolist())
    except zipfile.BadZipFile:
        raise ExtractionError("File is corrupt or not a valid Office document.") from None
    if total > MAX_UNZIPPED_BYTES:
        raise ExtractionError("File is too large once decompressed.")


def _html_to_utf8(data: bytes) -> bytes:
    """Re-encode legacy (Windows-1252) HTML as UTF-8 so accents survive the conversion."""
    try:
        data.decode("utf-8")
        return data
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace").encode("utf-8")


def _convert_with_markitdown(ext: str, data: bytes) -> str:
    if ext in OFFICE_ZIP_EXTENSIONS:
        _check_zip_size(data)
    if ext in {".html", ".htm"}:
        data = _html_to_utf8(data)
    try:
        result = _converter.convert_stream(io.BytesIO(data), file_extension=ext)
    except Exception:
        raise ExtractionError(
            "Could not read this file. It may be corrupt or password-protected."
        ) from None
    return result.text_content or ""
