"""Chunking tests: pure functions, no database or model needed."""

from app.indexer import split_text_into_chunks

DOC = """# NestJS Controllers

Controllers handle incoming requests.

## Routing

Use decorators to map routes.

## Providers

Providers are injectable classes.
"""


def test_empty_text_gives_no_chunks():
    assert split_text_into_chunks("", source_name="a.md") == []
    assert split_text_into_chunks("   \n\n  ", source_name="a.md") == []


def test_every_chunk_carries_the_source_filename():
    chunks = split_text_into_chunks(DOC, source_name="controllers.md")
    assert chunks
    assert {c.metadata.source for c in chunks} == {"controllers.md"}


def test_chunks_are_labelled_with_their_own_section_header():
    chunks = split_text_into_chunks(DOC, source_name="controllers.md")
    by_section = {c.metadata.section: c.content for c in chunks}

    assert "Use decorators to map routes." in by_section["Routing"]
    assert "Providers are injectable classes." in by_section["Providers"]
    assert "Providers are injectable" not in by_section["Routing"]


def test_a_title_with_no_body_is_attached_to_the_next_section():
    chunks = split_text_into_chunks(DOC, source_name="controllers.md")
    first = chunks[0]
    assert "# NestJS Controllers" in first.content
    assert "Controllers handle incoming requests." in first.content


def test_text_before_any_header_goes_to_the_general_section():
    chunks = split_text_into_chunks("Just a plain note.", source_name="note.txt")
    assert [c.metadata.section for c in chunks] == ["General"]


def test_a_header_inside_a_code_fence_does_not_start_a_section():
    text = "## Setup\n\nRun this:\n\n```bash\n# not a header\nnpm install\n```\n"
    chunks = split_text_into_chunks(text, source_name="setup.md")

    assert [c.metadata.section for c in chunks] == ["Setup"]
    assert "# not a header" in chunks[0].content


def test_a_code_fence_is_never_cut_in_half():
    code = "\n".join(f"line_{i} = {i}" for i in range(80))
    text = f"## Big\n\nIntro text.\n\n```python\n{code}\n```\n\nOutro."
    chunks = split_text_into_chunks(text, source_name="big.md", chunk_size=200)

    holders = [c for c in chunks if "```python" in c.content]
    assert len(holders) == 1
    assert "line_79 = 79" in holders[0].content
    assert holders[0].content.count("```") == 2


def test_blocks_are_packed_up_to_chunk_size_but_not_across_sections():
    paragraphs = "\n\n".join(f"Paragraph number {i} with some filler text." for i in range(30))
    text = f"## A\n\n{paragraphs}\n\n## B\n\nOnly in B."
    chunks = split_text_into_chunks(text, source_name="x.md", chunk_size=300)

    a_chunks = [c for c in chunks if c.metadata.section == "A"]
    assert len(a_chunks) > 1
    assert all("Only in B." not in c.content for c in a_chunks)
    assert [c.content for c in chunks if c.metadata.section == "B"] == ["## B\n\nOnly in B."]
