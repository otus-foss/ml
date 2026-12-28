# Ambiguity training shard

The generator produces 5,000 synthetic messages from 50 authored situations. Of those messages, 4,000 have no highlight and 1,000 have one complete gold phrase. All rows belong to the training split.

## Source diversity

* 25 two-request situations × 4 contexts × 10 variants × 4 languages give 4,000 rows. The contexts cover unclear references, newsletter examples, earlier requests and assignments to someone else. Each set of ten has eight abstentions and a matched pair. In each pair the same two requests appear in the same order. Only the assignment or resolution changes. The two gold answers swap. There are 400 such pairs across the four languages.
* 25 shorter situations × 2 phrasings × 5 contexts × 4 languages give 1,000 rows. Each phrasing has one positive and four negative contexts. These include personal booking facts that also appear in sample itineraries, ambiguous objects and copies of other people's instructions.
* Each situation keeps a single family ID across languages, phrasings and outcomes. The 9,000 candidates contain 1,680 distinct strings. All 856 distinct gold strings also occur as inactive candidates. The first, middle and last thirds of the body contain 270, 378 and 352 gold starts respectively, measured by code point.
* The generator draws on 16 framing paragraphs and 56 possible resolution texts per language across the two-request families. Quantities, weekdays, optional details, paragraph order and request order vary. Translations and slot changes do not count as independent situations.

## Local measurements

| Language | Rows | No gold | Median words | Over 150 | At least 150 | Eligible positives | Eligible positives within 8% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 1,250 | 1,000 | 174 | 884 | 884 | 184 | 184 |
| German | 1,250 | 1,000 | 157 | 768 | 792 | 174 | 171 |
| French | 1,250 | 1,000 | 170 | 883 | 883 | 184 | 184 |
| Italian | 1,250 | 1,000 | 161 | 842 | 851 | 180 | 179 |
| Total | 5,000 | 4,000 | | 3,377 | 3,410 | 722 | 718 |

A message is eligible at 150 words. The local count uses letter and digit runs with internal hyphens or apostrophes. It removes numbered list markers. Messages contain no separate quoted threads, signatures, HTML or exclusion masks. The stories and prior actions are part of the current body. These are source measurements, not reader or model scores.

The training labels preserve full phrases even if a display budget would skip one. Three German laundry requests of 15 words and one Italian mug request of 13 words exceed the local 8% limit in messages of at least 150 words. Each includes a condition.

| Candidate status | Count |
| --- | ---: |
| active | 1,000 |
| ambiguous | 1,800 |
| irrelevant | 4,360 |
| completed | 996 |
| withdrawn | 844 |

## Validation and limits

Run `python3 generate.py` in this folder to regenerate in memory, validate the JSONL and compare the regenerated data and digest with the saved files. The script checks unique IDs and bodies, uniqueness after case and punctuation normalization, family ownership, language totals, status alignment, and sorted, disjoint, exact code point slices. Sixteen candidates have a supplementary Unicode character before the start. The optional `--publish` mode creates the data and then its SHA-256 marker only in a fresh directory with the source files and this report.

The source files use English, German, French and Italian in that order. In the outcome tables, a means active, u ambiguous, i irrelevant, c completed and w withdrawn. The single-request contexts use @ for the candidate. Resolution sentences explain who owns a request. Only the request or important fact itself receives a span.

Repeated wording and similar structures may make this shard easier than natural mail. Most long messages concern volunteer or workplace tasks, with an informal tone and some Swiss usage. The short messages cover more personal situations. Ambiguity labels assume the reader has no other context. No independent language review or model evaluation was run. No real mail or held-out material was used.
