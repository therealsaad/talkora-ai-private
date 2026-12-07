"""Local, rights-gated PDF reference ingestion and scoped lexical retrieval.

Not a student endpoint or a curriculum approval mechanism. Raw PDFs and
indexes stay in ignored datasets/. No model calls or student data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import httpx

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "curriculum_sources" / "balbharati-en.json"
STORAGE = ROOT / "datasets" / "curriculum-pdfs"
MAX_BYTES = 100 * 1024 * 1024
MAX_PAGES = 500
MAX_PAGE_TEXT = 100_000
OFFICIAL = "ebooks.ebalbharati.in"


def official_url(url: str) -> str:
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.netloc != OFFICIAL or parsed.query
            or parsed.fragment or not re.fullmatch(r"/pdfs/[0-9]{6,16}\.pdf", parsed.path)):
        raise ValueError("Expected an official Balbharati PDF URL")
    return url


def catalog():
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def grade_dir(grade: int, storage: Path = STORAGE) -> Path:
    if type(grade) is not int or not 1 <= grade <= 10:
        raise ValueError("Select a grade from 1 to 10")
    return storage / f"g{grade:02d}"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(64 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def download(grade: int, url: str, *, storage: Path = STORAGE, client=None):
    """Official free-download source only. No redirect, no silent overwrite."""
    official_url(url)
    directory = grade_dir(grade, storage)
    directory.mkdir(parents=True, exist_ok=True)
    # Different editions coexist by official book ID.
    book = Path(urlsplit(url).path).stem
    target = directory / (book + ".pdf")
    meta = directory / (book + ".source.json")
    if target.exists():
        with target.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise ValueError("Existing file is not a PDF")
        if not meta.exists():
            raise ValueError("Existing PDF lacks source record; do not overwrite")
        saved = json.loads(meta.read_text(encoding="utf-8"))
        if saved.get("url") != url or saved.get("sha256") != digest(target):
            raise ValueError("Existing PDF differs from source record")
        return target
    temp = target.with_suffix(".part")
    # Exclusive file creation prevents concurrent runs writing the same PDF.
    try:
        out = temp.open("xb")
    except FileExistsError:
        raise ValueError("Download already in progress or stale .part file") from None
    try:
        def receive(http):
            with http.stream("GET", url, follow_redirects=False) as response:
                response.raise_for_status()
                size = 0
                for chunk in response.iter_bytes(64 * 1024):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise ValueError("PDF exceeds size limit")
                    out.write(chunk)
        with out:
            if client is not None:
                receive(client)
            else:
                with httpx.Client(timeout=60, trust_env=False) as http:
                    receive(http)
        with temp.open("rb") as stream:
            if stream.read(5) != b"%PDF-":
                raise ValueError("Source did not return a PDF")
        sha = digest(temp)
        temp.replace(target)
        write_json(meta, {"grade": grade, "url": url, "sha256": sha,
                          "editionVerified": False, "curriculumApproved": False})
    finally:
        temp.unlink(missing_ok=True)
    return target


def terms(text: str) -> list[str]:
    # Preserve combining vowel marks (Hindi/Marathi), unlike bare \w.
    text = unicodedata.normalize("NFKC", text).casefold()
    cleaned = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text)
    return [word for word in cleaned.split() if word]


def build_index(grade: int, url: str, *, first_page: int, last_page: int,
                rights_reference: str, edition: str, storage: Path = STORAGE):
    """Index a locally downloaded book only after operator confirms rights.
    Page numbers are physical PDF pages, not printed textbook page numbers.
    """
    from pypdf import PdfReader
    official_url(url)
    if not rights_reference.strip() or len(rights_reference) > 200:
        raise ValueError("Supply an applicable rights/permission reference")
    if not edition.strip() or len(edition) > 80:
        raise ValueError("Confirm edition from title page")
    if not 1 <= first_page <= last_page <= MAX_PAGES:
        raise ValueError("Invalid physical page range")
    directory = grade_dir(grade, storage)
    book = Path(urlsplit(url).path).stem
    path = directory / (book + ".pdf")
    source = json.loads((directory / (book + ".source.json")).read_text(encoding="utf-8"))
    if source.get("grade") != grade or source.get("url") != url or source.get("sha256") != digest(path):
        raise ValueError("Source mismatch")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("PDF exceeds size limit")
    reader = PdfReader(path)
    if reader.is_encrypted or len(reader.pages) > MAX_PAGES or last_page > len(reader.pages):
        raise ValueError("Unsupported PDF or page range")
    chunks, missing = [], []
    for page in range(first_page, last_page + 1):
        text = reader.pages[page - 1].extract_text() or ""
        if len(text) > MAX_PAGE_TEXT:
            raise ValueError("Page text exceeds limit")
        words = " ".join(text.split()).split()
        if not words:
            missing.append(page)
            continue
        # Stable page-scoped chunks; no invented content or automatic OCR.
        for offset in range(0, len(words), 140):
            chunk = " ".join(words[offset:offset + 160])
            chunks.append({"page": page, "chunk": offset // 140, "text": chunk})
    if not chunks:
        raise ValueError("No extractable text in selected pages")
    data = {"schema": 1, "grade": grade, "url": url, "sha256": source["sha256"],
            "edition": edition, "rightsReference": rights_reference,
            "curriculumApproved": False, "firstPage": first_page,
            "lastPage": last_page, "pagesWithoutText": missing, "chunks": chunks}
    output = directory / f"{book}.p{first_page}-{last_page}.index.json"
    write_json(output, data)
    return output


def retrieve(index: dict, *, grade: int, url: str, first_page: int, last_page: int,
             query: str, limit: int = 3):
    """Bounded lexical retrieval from exact book/grade/page range.

    Not semantic embeddings; no fallback to other books or grades.
    The returned text is local reference data, not approved spoken output.
    """
    official_url(url)
    if (index.get("schema") != 1 or index.get("grade") != grade or index.get("url") != url
            or not 1 <= first_page <= last_page
            or first_page < index.get("firstPage", 0)
            or last_page > index.get("lastPage", 0)
            or not 1 <= limit <= 5 or len(query) > 300):
        raise ValueError("Retrieval scope mismatch")
    tokens = set(terms(query))
    if not tokens:
        return []
    scoped = [c for c in index["chunks"] if first_page <= c["page"] <= last_page]
    counts = [Counter(terms(c["text"])) for c in scoped]
    frequency = Counter(t for count in counts for t in tokens if t in count)
    ranked = []
    for chunk, count in zip(scoped, counts):
        score = sum((1 + math.log(count[t])) * math.log(1 + len(scoped) / frequency[t])
                    for t in tokens if count[t])
        if score:
            ranked.append((score, chunk))
    ranked.sort(key=lambda item: (-item[0], item[1]["page"], item[1]["chunk"]))
    return [{"grade": grade, "url": url, "edition": index["edition"],
             "sha256": index["sha256"], "pdfPage": c["page"],
             "chunk": c["chunk"], "text": c["text"]} for _, c in ranked[:limit]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog")
    get = commands.add_parser("download")
    selection = get.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--grade", type=int)
    get.add_argument("--url")
    build = commands.add_parser("index")
    search = commands.add_parser("search")
    for command in (build, search):
        command.add_argument("--grade", type=int, required=True)
        command.add_argument("--url", required=True)
        command.add_argument("--first-page", type=int, required=True)
        command.add_argument("--last-page", type=int, required=True)
    build.add_argument("--rights-reference", required=True)
    build.add_argument("--edition", required=True)
    search.add_argument("--query", required=True)
    args = parser.parse_args()
    if args.command == "catalog":
        print(json.dumps(catalog(), ensure_ascii=False, indent=2))
        return
    if args.command == "download":
        if args.all and args.url:
            parser.error("--url requires --grade")
        books = catalog()["books"]
        selected = books if args.all else [b for b in books if b["grade"] == args.grade]
        if not selected:
            parser.error("Unsupported grade")
        failures = 0
        for book in selected:
            url = args.url or book["url"]
            if not url or (book["status"] == "older-candidate" and not args.url):
                print(f"Grade {book['grade']}: SKIPPED; confirm current link in official catalog")
                failures += 1
                continue
            try:
                path = download(book["grade"], url)
                print(f"Grade {book['grade']}: {path.name} (edition review pending)")
            except (httpx.HTTPError, OSError, ValueError) as exc:
                print(f"Grade {book['grade']}: FAILED ({type(exc).__name__})")
                failures += 1
        if failures:
            raise SystemExit(1)
        return
    if args.command == "index":
        print(build_index(args.grade, args.url, first_page=args.first_page, last_page=args.last_page,
                          rights_reference=args.rights_reference, edition=args.edition))
        return
    official_url(args.url)
    book = Path(urlsplit(args.url).path).stem
    directory = grade_dir(args.grade)
    index = json.loads((directory / f"{book}.p{args.first_page}-{args.last_page}.index.json").read_text(encoding="utf-8"))
    if index.get("sha256") != digest(directory / (book + ".pdf")):
        raise ValueError("Index source PDF changed")
    print(json.dumps(retrieve(index, grade=args.grade, url=args.url, first_page=args.first_page,
                              last_page=args.last_page, query=args.query), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
