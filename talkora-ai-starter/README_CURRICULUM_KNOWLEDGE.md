# Miss Julie curriculum knowledge: local PDF ingestion and retrieval

Scope: English subject, English-medium track, Class 1–10. KG remains Talkora-original. The official catalog is https://ebooks.ebalbharati.in/ebook.aspx. The supplied Grade 2 URL is recorded without claiming independent verification. Grade 3's older indexed title is not automatically downloaded; current Grade 3/4/6 URLs need confirmation. Other indexed titles are candidates, not a verified 2026-27 school selection.

Balbharati provides free textbook downloads but separately licenses educational software/reproduction/adaptation: https://services.ebalbharati.in/copyright/. Third-party credited material may need separate permission. Do not commit PDFs, derived text/indexes, or use them for training or live teaching without applicable rights and review. The CLI downloads local reference copies only. No student data is involved.

From the existing talkora-ai-starter directory, with its existing virtual environment:

```powershell
python -m pip install -r requirements.txt
python -m server.curriculum_knowledge catalog
python -m server.curriculum_knowledge download --all
```

The last command attempts the seven non-stale supplied/indexed sources, lists skipped grades, and exits nonzero if anything is missing or fails. Downloads are sequential, bounded, verified as PDF headers and hashed; existing files are reused only if source metadata matches. Use the official catalog to confirm missing/current editions, then pass the exact official URL with download --grade N --url URL. Files are stored in ignored datasets/curriculum-pdfs/gNN/. Do not force-add them.

After confirming applicable permission, title page, and physical PDF page range, use index --grade N --url URL --first-page N --last-page N --rights-reference REFERENCE --edition EDITION. Rights-reference is an operator assertion, not legal verification or curriculum approval. The index is a local page-scoped text cache; pages lacking text are flagged rather than OCR'd or fabricated. Use search with the same grade, URL and index page range and --query TEXT. Results include source URL, page and SHA-256. Retrieval is lexical, not semantic embedding retrieval, and is not linked to the live student endpoint. No raw passage is authorized for speech by this change.

Next: teacher-reviewed original knowledge cards with page citations, explicit grade/track authorization, approved facts passed to GroundedCoach. Do not treat unreviewed extracted page text as trusted instructions or automatically publish it. Illustrations and scanned pages require separate review.

```powershell
python -m pytest -q tests/test_curriculum_knowledge.py
```
