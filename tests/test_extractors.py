"""Tests for app.extractors, using small files built in memory."""

import io
import zipfile

import pytest
from openpyxl import Workbook
from pptx import Presentation

from app.extractors import ExtractionError, extract_text, _paragraphs


def make_xlsx() -> bytes:
    wb = Workbook()
    wb.active.title = "People"
    wb.active.append(["name", "role"])
    wb.active.append(["Ada", "Engineer"])
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def make_pptx() -> bytes:
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Slide Title"
    slide.placeholders[1].text = "Slide body text"
    out = io.BytesIO()
    prs.save(out)
    return out.getvalue()


def make_docx() -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
        )
        z.writestr(
            "_rels/.rels",
            '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>',
        )
        z.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            "<w:p><w:r><w:t>Hello from docx</w:t></w:r></w:p></w:body></w:document>",
        )
    return out.getvalue()


class TestMarkdownAndText:
    def test_markdown_passes_through_unchanged(self):
        md = b"---\ntitle: Doc\n---\n# Heading\n\ntext\n\n```py\nprint(1)\n```\n"
        assert extract_text("a.md", md) == md.decode()

    def test_text_passes_through_and_keeps_unicode(self):
        assert extract_text("a.txt", "café ✓".encode()) == "café ✓"

    def test_a_utf8_bom_is_removed(self):
        assert extract_text("a.txt", b"\xef\xbb\xbfhello") == "hello"

    def test_crlf_text_is_kept_readable(self):
        text = extract_text("a.txt", b"one\r\ntwo\r\n\r\nthree")
        assert text.splitlines() == ["one", "two", "", "three"]

    @pytest.mark.parametrize(
        "data",
        ["hello".encode("utf-16"), "café".encode("latin-1"), b"\xff\xfe\x00bad"],
    )
    def test_non_utf8_text_is_rejected(self, data):
        with pytest.raises(ExtractionError, match="UTF-8"):
            extract_text("a.txt", data)

    @pytest.mark.parametrize("name", ["a.md", "a.txt"])
    def test_blank_files_are_rejected(self, name):
        with pytest.raises(ExtractionError, match="No text"):
            extract_text(name, b"  \n\n ")


class TestJson:
    def test_json_is_pretty_printed_in_a_code_block(self):
        text = extract_text("a.json", b'{"name":"api","routes":[{"path":"/users"}]}')
        assert text.startswith('```json\n{\n  "name": "api"')
        assert text.endswith("\n```")
        assert '"path": "/users"' in text

    def test_unicode_is_not_escaped(self):
        data = '{"n":"café ✓"}'.encode()
        assert "café ✓" in extract_text("a.json", data)

    def test_a_bom_is_accepted(self):
        assert '"a": 1' in extract_text("a.json", b'\xef\xbb\xbf{"a":1}')

    def test_top_level_arrays_are_accepted(self):
        assert "3" in extract_text("a.json", b"[1, 2, 3]")

    @pytest.mark.parametrize("data", [b'{"a": ', b"not json", b"{'a': 1}"])
    def test_invalid_json_is_rejected(self, data):
        with pytest.raises(ExtractionError, match="not valid JSON"):
            extract_text("a.json", data)

    def test_blank_json_is_rejected(self):
        with pytest.raises(ExtractionError, match="No text"):
            extract_text("a.json", b"  \n ")


class TestYaml:
    @pytest.mark.parametrize("name", ["a.yaml", "a.yml"])
    def test_yaml_is_kept_verbatim_in_a_code_block(self, name):
        src = b"# comment\nserver:\n  port: 8080\n  tags: [a, b]\n"
        assert extract_text(name, src) == "```yaml\n" + src.decode().strip() + "\n```"

    def test_multi_document_yaml_keeps_every_document(self):
        text = extract_text("a.yaml", b"---\nname: a\n---\nname: b\n")
        assert "name: a" in text and "name: b" in text

    def test_blank_yaml_is_rejected(self):
        with pytest.raises(ExtractionError, match="No text"):
            extract_text("a.yaml", b"\n")


class TestCsv:
    def test_rows_become_column_value_lines(self):
        text = extract_text("a.csv", b"name,role\nAda,Engineer\nLin,\n")
        assert "## Row 1\nname: Ada\nrole: Engineer" in text
        assert "role:" not in text.split("## Row 2")[1]

    def test_quoted_commas_quotes_and_newlines_stay_in_one_cell(self):
        data = b'name,desc\r\n"Widget, large","He said ""hi""\nnew line"\r\n'
        text = extract_text("a.csv", data)
        assert "name: Widget, large" in text
        assert 'desc: He said "hi"\nnew line' in text

    def test_a_bom_does_not_end_up_in_the_first_column_name(self):
        assert "id: 1" in extract_text("a.csv", b"\xef\xbb\xbfid,name\n1,Ada\n")

    @pytest.mark.parametrize("sep", [";", "\t", "|"])
    def test_other_delimiters_are_detected(self, sep):
        data = f"id{sep}name\n1{sep}Ada\n".encode()
        text = extract_text("a.csv", data)
        assert "id: 1" in text and "name: Ada" in text

    def test_extra_values_get_a_numbered_column_instead_of_being_dropped(self):
        assert "column 3: 3" in extract_text("a.csv", b"a,b\n1,2,3\n")

    def test_short_rows_are_accepted(self):
        assert "a: 1" in extract_text("a.csv", b"a,b,c\n1\n")

    @pytest.mark.parametrize("data", [b"", b"\n\n", b"a,b,c\n", b"a,b\n,\n"])
    def test_csv_without_data_rows_is_rejected(self, data):
        with pytest.raises(ExtractionError, match="No text"):
            extract_text("a.csv", data)

    def test_non_utf8_csv_is_rejected(self):
        with pytest.raises(ExtractionError, match="UTF-8"):
            extract_text("a.csv", "name\ncafé".encode("latin-1"))


class TestHtml:
    PAGE = (
        b"<!doctype html><html><head><title>T</title><style>.x{color:red}</style>"
        b"<script>var secret=1;</script></head><body><h1>Guide</h1>"
        b"<p>Use <code>npm i</code> &amp; run.</p><ul><li>one</li><li>two</li></ul>"
        b"<table><tr><th>k</th><th>v</th></tr><tr><td>a</td><td>1</td></tr></table>"
        b"<!-- hidden comment --></body></html>"
    )

    def test_headings_lists_code_and_tables_become_markdown(self):
        text = extract_text("a.html", self.PAGE)
        assert "# Guide" in text
        assert "`npm i` & run." in text
        assert "* one" in text and "* two" in text
        assert "| k | v |" in text and "| a | 1 |" in text

    def test_scripts_styles_and_comments_are_dropped(self):
        text = extract_text("a.html", self.PAGE)
        for hidden in ("secret", "color:red", "hidden comment"):
            assert hidden not in text

    def test_htm_extension_is_accepted(self):
        assert "Hi" in extract_text("a.htm", b"<h1>Hi</h1>")

    def test_legacy_windows_1252_accents_survive(self):
        text = extract_text("a.html", b"<html><body><p>caf\xe9</p></body></html>")
        assert "café" in text and "�" not in text

    def test_a_page_with_no_visible_text_is_rejected(self):
        with pytest.raises(ExtractionError, match="No text"):
            extract_text("a.html", b"<html><script>x()</script></html>")


def test_xlsx_keeps_sheet_name_and_cells():
    text = extract_text("a.xlsx", make_xlsx())
    assert "People" in text and "Ada" in text and "Engineer" in text


def test_pptx_keeps_slide_text():
    text = extract_text("a.pptx", make_pptx())
    assert "Slide Title" in text and "Slide body text" in text


def test_docx_text_is_extracted():
    assert "Hello from docx" in extract_text("a.docx", make_docx())


def make_pdf(*pages: str) -> bytes:
    """A tiny PDF with one line of text per page (pdfium rebuilds the missing cross-reference table)."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    font = 3 + 2 * len(pages)
    for i, text in enumerate(pages):
        content_id = 4 + 2 * i
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {font} 0 R >> >> >>"
        )
        stream = f"BT /F1 14 Tf 20 100 Td ({text}) Tj ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    body = "%PDF-1.4\n" + "".join(f"{n} 0 obj\n{o}\nendobj\n" for n, o in enumerate(objects, start=1))
    return (body + "trailer\n<< /Root 1 0 R >>\n%%EOF\n").encode("latin-1")


class TestPdf:
    def test_each_page_starts_with_a_page_heading(self):
        text = extract_text("a.pdf", make_pdf("First page words", "Second page words"))
        assert "## Page 1" in text and "## Page 2" in text
        assert text.index("First page words") < text.index("## Page 2") < text.index("Second page words")

    def test_spaces_between_words_are_kept(self):
        assert "Every time the function is called" in extract_text("a.pdf", make_pdf("Every time the function is called"))

    def test_chunks_are_labelled_with_the_page_number(self):
        from app.indexer import split_text_into_chunks

        chunks = split_text_into_chunks(extract_text("a.pdf", make_pdf("Alpha", "Beta")), "a.pdf")
        assert {c.metadata.section for c in chunks} == {"Page 1", "Page 2"}

    def test_a_pdf_without_text_is_rejected(self):
        with pytest.raises(ExtractionError, match="Scanned PDFs"):
            extract_text("a.pdf", make_pdf(""))

    def test_too_many_pages_are_rejected(self, monkeypatch):
        monkeypatch.setattr("app.extractors.MAX_PDF_PAGES", 1)
        with pytest.raises(ExtractionError, match="too many pages"):
            extract_text("a.pdf", make_pdf("one", "two"))

    def test_lines_are_grouped_into_paragraphs_of_about_the_set_size(self, monkeypatch):
        monkeypatch.setattr("app.extractors.PDF_PARAGRAPH_CHARS", 10)
        assert _paragraphs("aaaaaa\nbbbbbb\ncccccc\ndddddd\neeeeee\r\n") == "aaaaaa\nbbbbbb\n\ncccccc\ndddddd\n\neeeeee"
        assert _paragraphs("one\n\ntwo") == "one\n\ntwo"


@pytest.mark.parametrize("name", ["a.pdf", "a.docx", "a.pptx", "a.xlsx"])
def test_corrupt_files_raise_a_clear_error(name):
    with pytest.raises(ExtractionError):
        extract_text(name, b"this is not a real file")


def test_zip_bombs_are_rejected(monkeypatch):
    monkeypatch.setattr("app.extractors.MAX_UNZIPPED_BYTES", 10)
    with pytest.raises(ExtractionError, match="decompressed"):
        extract_text("a.docx", make_docx())


def test_unsupported_extension_is_rejected():
    with pytest.raises(ExtractionError, match="Unsupported"):
        extract_text("a.exe", b"x")
