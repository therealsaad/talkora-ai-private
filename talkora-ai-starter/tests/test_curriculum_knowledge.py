import json
from pathlib import Path

import httpx
import pytest
from pypdf import PdfWriter

from server.curriculum_knowledge import (
    build_index, catalog, digest, download, official_url, retrieve, terms,
)

URL = "https://ebooks.ebalbharati.in/pdfs/203060001.pdf"


def test_catalog_covers_grades_without_inventing_links():
    books = catalog()["books"]
    assert [b["grade"] for b in books] == list(range(1, 11))
    assert books[1]["url"] == URL
    assert books[3]["url"] is None
    for b in books:
        if b["url"]:
            assert official_url(b["url"]) == b["url"]


@pytest.mark.parametrize("url", [
    "http://ebooks.ebalbharati.in/pdfs/203060001.pdf",
    "https://ebooks.ebalbharati.in.evil.test/pdfs/203060001.pdf",
    "https://ebooks.ebalbharati.in/pdfs/../private.pdf",
    URL + "?x=1", URL + "#page=2",
])
def test_rejects_noncanonical_urls(url):
    with pytest.raises(ValueError):
        official_url(url)


def test_download_validates_and_reuses_source(tmp_path):
    calls = []
    def handler(request):
        calls.append(request.url)
        return httpx.Response(200, content=b"%PDF-1.7\nsynthetic test")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        path = download(2, URL, storage=tmp_path, client=client)
        assert path.read_bytes().startswith(b"%PDF-")
        assert download(2, URL, storage=tmp_path, client=client) == path
        assert len(calls) == 1
        source = json.loads(path.with_suffix(".source.json").read_text())
        assert source["sha256"] == digest(path)
        assert source["curriculumApproved"] is False
        path.write_bytes(b"%PDF-1.7\nchanged")
        with pytest.raises(ValueError, match="differs"):
            download(2, URL, storage=tmp_path, client=client)


@pytest.mark.parametrize("status,content", [(200, b"<html>error</html>"), (302, b"redirect")])
def test_bad_download_has_no_pdf(tmp_path, status, content):
    with httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(status, content=content,
                                       headers={"Location": "https://other.test/file.pdf"})
    )) as client:
        with pytest.raises((httpx.HTTPError, ValueError)):
            download(2, URL, storage=tmp_path, client=client)
    assert not list(tmp_path.rglob("*.pdf"))
    assert not list(tmp_path.rglob("*.part"))


def test_scoped_retrieval_and_unicode_marks():
    index = {"schema": 1, "grade": 2, "url": URL, "edition": "synthetic",
             "sha256": "test-hash", "firstPage": 1, "lastPage": 3,
             "chunks": [{"page": 1, "chunk": 0, "text": "Glad means happy."},
                        {"page": 2, "chunk": 0, "text": "A holiday is a day off."},
                        {"page": 3, "chunk": 0, "text": "Glad glad glad."}]}
    result = retrieve(index, grade=2, url=URL, first_page=1, last_page=2, query="glad")
    assert [r["pdfPage"] for r in result] == [1]
    assert result[0]["sha256"] == "test-hash"
    assert terms("सुट्टी छुट्टी") == ["सुट्टी", "छुट्टी"]
    with pytest.raises(ValueError, match="scope"):
        retrieve(index, grade=5, url=URL, first_page=1, last_page=2, query="glad")


def test_index_requires_rights_and_reports_blank_pdf(tmp_path):
    directory = tmp_path / "g02"
    directory.mkdir()
    path = directory / "203060001.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(path)
    path.with_suffix(".source.json").write_text(json.dumps(
        {"grade": 2, "url": URL, "sha256": digest(path)}))
    with pytest.raises(ValueError, match="rights"):
        build_index(2, URL, first_page=1, last_page=1, rights_reference="",
                    edition="synthetic", storage=tmp_path)
    with pytest.raises(ValueError, match="No extractable text"):
        build_index(2, URL, first_page=1, last_page=1, rights_reference="synthetic fixture",
                    edition="synthetic", storage=tmp_path)
