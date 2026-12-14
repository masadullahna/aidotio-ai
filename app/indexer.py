"""Markdown loading and section-aware chunking for document indexing."""

import re
from pathlib import Path
from typing import List, Tuple
from app.schemas import ChunkMetadata, DocumentChunk

HEADER_PATTERN = re.compile(r"^#{1,6}\s+(.+?)\s*$")

# Part of every document's content hash. Bump it whenever the chunking logic changes, so stored documents are
# re-chunked and re-embedded the next time they are uploaded instead of being skipped as unchanged.
CHUNKER_VERSION = "1"
DEFAULT_CHUNK_SIZE = 500


def _split_sections(text: str) -> List[Tuple[str, str]]:
    """Split markdown into (header, body) sections; lines inside code fences never start a section."""
    sections: List[Tuple[str, List[str]]] = [("General", [])]
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else HEADER_PATTERN.match(line)
        if match:
            sections.append((match.group(1), [line]))
        else:
            sections[-1][1].append(line)
    return [
        (header, "\n".join(lines).strip())
        for header, lines in sections
        if "".join(lines).strip()
    ]


def _split_blocks(body: str) -> List[str]:
    """Split a section body into paragraph blocks on blank lines, keeping code fences whole."""
    blocks: List[str] = []
    current: List[str] = []
    in_fence = False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if current:
                blocks.append("\n".join(current).strip())
                current = []
            continue
        current.append(line)
    if current:
        blocks.append("\n".join(current).strip())
    return [b for b in blocks if b]


def split_text_into_chunks(
    text: str,
    source_name: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> List[DocumentChunk]:
    """
    Split markdown into section-aware DocumentChunk objects.
    Every chunk is labelled with the header of the section it came from, so citations
    stay accurate. Blocks are packed up to chunk_size within a section, never across
    sections, and fenced code blocks are never cut in half.
    """
    chunks: List[DocumentChunk] = []
    carried_header_line = ""

    for header, body in _split_sections(text):
        # A header with no body (e.g. a document title) is attached to the next section.
        if "\n" not in body and HEADER_PATTERN.match(body):
            carried_header_line = f"{carried_header_line}\n{body}".strip()
            continue
        if carried_header_line:
            body = f"{carried_header_line}\n\n{body}"
            carried_header_line = ""

        current = ""
        for block in _split_blocks(body):
            if current and len(current) + len(block) >= chunk_size:
                chunks.append(
                    DocumentChunk(
                        content=current,
                        metadata=ChunkMetadata(source=source_name, section=header),
                    )
                )
                current = block
            else:
                current = f"{current}\n\n{block}".strip()
        if current:
            chunks.append(
                DocumentChunk(
                    content=current,
                    metadata=ChunkMetadata(source=source_name, section=header),
                )
            )

    return chunks


def load_documents_from_dir(docs_dir: str) -> List[DocumentChunk]:
    """
    Load all .md and .txt files from the given directory and split them into DocumentChunk objects.
    """
    all_chunks: List[DocumentChunk] = []
    base_path = Path(docs_dir)

    if not base_path.exists():
        return all_chunks

    for file_path in base_path.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in [".md", ".txt"]:
            content = file_path.read_text(encoding="utf-8")
            file_chunks = split_text_into_chunks(content, source_name=file_path.name)
            all_chunks.extend(file_chunks)

    return all_chunks
