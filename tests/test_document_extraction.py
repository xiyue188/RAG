"""仅用临时合成文件验证文档提取，不启动摄入服务或模型。"""

import pytest
from docx import Document
from docx.oxml import OxmlElement
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from rag.ingestion import read_document_file


def test_docx_preserves_body_and_nested_table_order(tmp_path):
    path = tmp_path / "nested.DOCX"
    doc = Document()
    doc.add_paragraph("开头")
    table = doc.add_table(rows=2, cols=2)
    cell = table.cell(0, 0)
    cell.text = "表内前段"
    nested = cell.add_table(rows=1, cols=2)
    nested.cell(0, 0).text = "内左"
    nested.cell(0, 1).text = "内右"
    cell.add_paragraph("表内后段")
    table.cell(0, 1).text = "右上"
    table.cell(1, 0).text = "左下"
    table.cell(1, 1).text = "右下"
    doc.add_paragraph("表间")
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "第二表"
    doc.add_paragraph("结尾")
    doc.save(path)
    original = path.read_bytes()

    assert read_document_file(path).split() == [
        "开头", "表内前段", "内左", "内右", "表内后段", "右上", "左下", "右下",
        "表间", "第二表", "结尾",
    ]
    assert path.read_bytes() == original


def test_docx_table_only_emits_merged_content_once_but_keeps_equal_cells(tmp_path):
    path = tmp_path / "merged.docx"
    doc = Document()
    table = doc.add_table(rows=2, cols=3)
    table.cell(0, 0).text = "横左"
    table.cell(0, 1).text = "横右"
    table.cell(0, 0).merge(table.cell(0, 1))
    table.cell(0, 2).text = "纵上"
    table.cell(1, 2).text = "纵下"
    table.cell(0, 2).merge(table.cell(1, 2))
    table.cell(1, 0).text = "同值"
    table.cell(1, 1).text = "同值"
    doc.save(path)

    assert read_document_file(path).split() == ["横左", "横右", "纵上", "纵下", "同值", "同值"]


def test_docx_keeps_inline_content_control_between_runs_in_cell(tmp_path):
    path = tmp_path / "form.docx"
    doc = Document()
    paragraph = doc.add_table(rows=1, cols=1).cell(0, 0).paragraphs[0]
    paragraph.add_run("期限\t")
    control = OxmlElement("w:sdt")
    content = OxmlElement("w:sdtContent")
    content.append(paragraph.add_run("3")._r)
    control.append(content)
    paragraph._p.append(control)
    paragraph.add_run(" 天\n结束")
    doc.save(path)

    assert read_document_file(path) == "期限\t3 天\n结束"


def test_docx_rejects_whitespace_only_body_and_table(tmp_path):
    path = tmp_path / "blank.docx"
    doc = Document()
    doc.add_paragraph(" \t ")
    doc.add_table(rows=1, cols=1).cell(0, 0).text = " \n "
    doc.save(path)

    with pytest.raises(ValueError, match="DOCX.*文本"):
        read_document_file(path)


def _write_pdf(path, *streams):
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for data in streams:
        page = writer.add_blank_page(width=100, height=100)
        page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
        stream = DecodedStreamObject()
        stream.set_data(data)
        page.replace_contents(stream)
    writer.write(str(path))


FIRST = b"BT /F1 12 Tf 10 50 Td (first) Tj ET"
LAST = b"BT /F1 12 Tf 10 50 Td (last) Tj ET"
# 只有一幅 1x1 灰度图，没有文字层。
IMAGE = b"q 10 0 0 10 0 0 cm BI /W 1 /H 1 /CS /G /BPC 8 /F /AHx ID 00> EI Q"


def test_pdf_keeps_readable_pages_in_order(tmp_path):
    path = tmp_path / "text.PDF"
    _write_pdf(path, FIRST, LAST)

    assert read_document_file(path) == "first\n\nlast"


@pytest.mark.parametrize("streams, page_number", [
    pytest.param((IMAGE,), 1, id="image-only"),
    pytest.param((FIRST, IMAGE, LAST), 2, id="mixed"),
    pytest.param((FIRST, b"BT /F1 12 Tf (   ) Tj ET"), 2, id="whitespace"),
    pytest.param((FIRST, LAST, b"BT /F1 12 Tf (broken"), 3, id="damaged-stream"),
])
def test_pdf_unreadable_page_fails_whole_file_with_page_number(tmp_path, streams, page_number):
    path = tmp_path / "unreadable.pdf"
    _write_pdf(path, *streams)
    original = path.read_bytes()

    with pytest.raises(ValueError, match=rf"PDF.*第\s*{page_number}\s*页"):
        read_document_file(path)
    assert path.read_bytes() == original


def test_pdf_without_pages_is_not_a_success(tmp_path):
    path = tmp_path / "empty.pdf"
    _write_pdf(path)

    with pytest.raises(ValueError, match="PDF.*页"):
        read_document_file(path)
