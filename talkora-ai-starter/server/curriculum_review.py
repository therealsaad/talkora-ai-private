"""Offline review workflow for all canonical levels. No publication or model calls.

Validate operator-reviewed original facts against locally downloaded PDF hashes
and physical pages. Draft fact proposals are deliberately not live cards.
"""
import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from .curriculum_knowledge import ROOT, STORAGE, digest, grade_dir, catalog
from .reviewed_knowledge import ReviewedPack, MAX_PACK_BYTES


def level_ids():
    return [f"g{grade:02d}-l{level:02d}" for grade in range(11) for level in range(1, 11)]


def verify_pack(path: Path, storage: Path = STORAGE):
    from pypdf import PdfReader
    with path.open("rb") as handle:
        raw = handle.read(MAX_PACK_BYTES + 1)
    if len(raw) > MAX_PACK_BYTES:
        raise ValueError("Pack exceeds review budget")
    pack = ReviewedPack.model_validate_json(raw)
    verified = {}
    for card in pack.cards:
        book = Path(urlsplit(card.pdfUrl).path).stem
        pdf = grade_dir(card.grade, storage) / (book + ".pdf")
        identity = (pdf, card.sourceSha256)
        if identity not in verified:
            if digest(pdf) != card.sourceSha256:
                raise ValueError("PDF hash differs from reviewed card")
            reader = PdfReader(pdf)
            if reader.is_encrypted or len(reader.pages) > 500:
                raise ValueError("Unsupported source PDF")
            verified[identity] = len(reader.pages)
        if card.pdfPage > verified[identity]:
            raise ValueError("Physical page outside source PDF")
    return {"validatedCards": len(pack.cards), "checkedSources": len(verified),
            "levelsWithCards": sorted({card.lessonKey for card in pack.cards}),
            "publicationAuthorized": False}


def coverage(pack=None):
    books = {book["grade"]: book for book in catalog()["books"]}
    counts = {}
    for card in pack.cards if pack else []:
        counts[card.lessonKey] = counts.get(card.lessonKey, 0) + 1
    return [{"levelId": level, "sourceStatus": books.get(int(level[1:3]), {}).get("status", "original-KG"),
             "cardsInPack": counts.get(level, 0), "classroomAcceptance": "not-verified"}
            for level in level_ids()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-pack", type=Path)
    args = parser.parse_args()
    if args.verify_pack:
        print(json.dumps(verify_pack(args.verify_pack), indent=2))
    else:
        print(json.dumps(coverage(), indent=2))


if __name__ == "__main__":
    main()
