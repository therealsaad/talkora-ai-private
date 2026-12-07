# Review and coverage workflow

Run `python -m server.curriculum_review` from talkora-ai-starter to enumerate all 110 canonical grade/level IDs without assuming any are published. The draft Class 2 original concept proposals in curriculum_sources are not approved cards; they contain no copied poem or textbook passage. Educators must verify the exact activity objective, current edition, permissions, page references and bilingual wording.

With a real approved local pack, run `python -m server.curriculum_review --verify-pack datasets/curriculum-knowledge/reviewed-cards.json`. The command verifies the approved schema, actual local PDF hash and physical page bounds. It cannot certify legal permissions, accurate page meaning, reviewer authority or classroom readiness. No source content or approval is fabricated; no student or production data is accessed. KG requires original curriculum rather than Balbharati PDF cards.
