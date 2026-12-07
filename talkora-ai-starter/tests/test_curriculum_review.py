import json

import pytest
from pypdf import PdfWriter

from server.curriculum_review import coverage, level_ids, verify_pack
from server.curriculum_knowledge import digest
from test_reviewed_knowledge import card


def test_110_levels_without_fabricating_approval():
    ids = level_ids()
    assert len(ids) == len(set(ids)) == 110
    assert ids[0] == "g00-l01" and ids[-1] == "g10-l10"
    assert all(row["classroomAcceptance"] == "not-verified" for row in coverage())
    assert all(row["cardsInPack"] == 0 for row in coverage())


def test_pack_requires_actual_source_hash_and_physical_page(tmp_path):
    folder = tmp_path / "g02"
    folder.mkdir()
    pdf = folder / "203060001.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.write(pdf)
    path = tmp_path / "pack.json"
    def write(**changes):
        path.write_text(json.dumps({"version": 1, "cards": [
            card(sourceSha256=digest(pdf), pdfPage=1, **changes)
        ]}), encoding="utf-8")
    write()
    assert verify_pack(path, tmp_path)["publicationAuthorized"] is False
    pdf.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        verify_pack(path, tmp_path)
