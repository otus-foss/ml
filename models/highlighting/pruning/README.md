# Propose phrases, then check them against the conversation

This experiment runs in Python on synthetic conversations. Mail does not load these weights.
Use one Reader per conversation. Supply the current plain text, optional UTF-16 exclusions,
and up to five earlier and four later plain-text messages in chronological order.
The caller must establish thread membership and account identity. The reader has no mailbox
access. Re-run predict with the full updated context when a reply arrives, then discard the
previous selection. Drop the reader when leaving the thread. Its cache holds up to 128
phrase embeddings in memory and uses the phrase text as the key.

## Decisions

The frozen four-layer multilingual E5 encoder embeds each distinct phrase once. A detector
trained with extra weight on positive examples proposes phrases at 0.20. A second head
compares each proposal with up to twelve pieces of evidence from the current message and
nearby turns. Attention uses the embedding pair, shared words, numeric overlap and relative
message direction. The pruner learns active, completed, withdrawn, replaced, redundant and
uncertain. Background text teaches it to abstain. Only an active probability of at least
0.95 can reach selection. That number is a cutoff, not a measured probability of correctness.

The display budget comes last. At most four whole phrases can appear. Less, Balanced and
More retain the earlier setting's choices at 5%, 8% and 10%. The first accepted phrase
may exceed the budget. A phrase longer than twelve words is skipped. Minimum length
still applies separately. Offsets always point into the current message. No prediction
authorizes a strikethrough, a change to a task or a change to grouping.

## Run locally

Use the Python environment and compact encoder assets from the parent guide. Start in
this directory. Use a new private output directory for each run.

```sh
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1
umask 077
D=$(mktemp -d)
A=../training/assets
python -m unittest test_pipeline
python corpus.py "$D"
python embed.py "$A" "$D"
python train.py "$D"
python parity.py "$A" "$D"
python diagnose.py "$A" "$D"
python replay.py ../../../datasets/highlighting/quality "$A" "$D"
```

The three generators each supply ten families. The first seven sorted families per source
train the heads, one supplies calibration diagnostics and two measure generalization.
Translations and mirrored variants stay together. The independent diagnostic uses different
wording. After the first run it serves as a regression test. Use unseen cases for new claims.
The replay compares selection on labeled phrases with the prior policy and measures
the complete predictor on the earlier development messages.

## First run, 28 December 2026

The first diagnostic and replay used a limit of four earlier messages. The final
reader accepts five because 4,000 generated conversations contain five. We kept
the original diagnostic scores and checked cache parity again with the final limit.

Keep this model out of Mail. On 32 independently written pairs in English, German,
French and Italian, the reader found one of 64 active phrases and made one other mark.
It got both messages right in zero pairs. All three amounts gave the same result with
the minimum length disabled.

The generators produced 120,000 conversations with 244,640 labeled phrases.
Training used 84,000 conversations. We reserved 12,000 for calibration and 24,000
for development. On those development families the detector proposed all 25,808 active
phrases. The pruner kept 24,235 correct and 1,604 incorrect phrases before selection.
Of the errors, 496 were completed, 387 withdrawn, 442 replaced, 88 redundant and 191
uncertain. These generators share wording across families, which limits what the
93.8% precision and 93.9% recall tell us about unfamiliar mail.

On 1,536 earlier synthetic development emails, we passed the correct phrases directly
to selection. Of 1,680 phrases, Less retained 1,129 instead of 499, Balanced retained
1,186 instead of 947 and More retained 1,247 instead of 1,069. This measures how much
the display rules allow when detection is perfect.

With the actual predictor and Balanced, 998 emails passed the 150-word minimum.
Of 413 highlights, 204 were supported and 128 overlapped completed or withdrawn text.
The reader found 204 of 1,173 facts. That gives 49.4% precision and 17.4% recall.

Fresh and cached embeddings gave identical selections across 216 conversations
and 194 marks. The two heads add 360,896 bytes to the encoder and tokenizer for
12,109,578 bytes total. Phone latency and battery use remain unmeasured.
The exported heads have SHA-256
`2fe802c51a61f136989322d5a3052a0f2358efc8f51f9cf200fa6537f8ca0d77`.

For the next experiment, measure losses at phrase splitting, detection and pruning
separately on fresh wording. Include paired replies where only the speaker or the scope
of a cancellation changes. The current reader knows earlier and later turns but has
no speaker identity or ordering within each direction.

## Speaker and reply order

Use `OrderedReader` with the same current message and chronological lists as before.
Each turn can supply a trusted `speaker` relative to the original request. Use
`sender` for the requester, `me` for the account owner and `other` for a third party.
Plain strings and omitted roles remain unknown. Reject an invalid role. Never infer
roles from a signature or display name. This experiment assumes an incoming request.

The detector and recurrent status classifier share four frozen encoder layers.
The classifier processes earlier messages, other clauses in the current email and
later replies in order. It sees the speaker and whether each sentence belongs to the
last message on its side of the current email. A new reply changes the sequence even
if all its words are cached. The reader still requires the caller to resubmit the thread.

Two GPT authors wrote 160 scenarios. Another 16 test what happens when the same two
updates arrive in reverse order. Each training row supplies two outcomes plus a version
before either reply. The six tab-separated fields are language, message with one
bracketed request, two reply sequences and their two status labels. Each reply begins
with its role and a vertical bar. A tilde separates replies.

Training combines these 528 conversations with 916 examples from the original fit
split. We weighted each manually composed training example six times as heavily as a
generated one. All 25 epochs use the same frozen encoder. The detection and retention
thresholds remain 0.20 and 0.95.

Start in this directory with the paths from the first run. Set QUALITY to the private
directory with the earlier development data and its manifest. Keep the independent
files outside Git. Set PRIVATE_TESTS to the folder containing unseen.tsv and order.tsv.
Only run the paired comparison once per fresh set. The script checks for duplicate
current messages and exact overlap with training. It cannot rule out related wording.

```sh
python -m unittest test_pipeline test_ordered
NEXT=$(mktemp -d)
cp "$PRIVATE_TESTS/unseen.tsv" "$PRIVATE_TESTS/order.tsv" "$NEXT"/
python ordered.py "$A" "$NEXT"
python compare.py "$A" "$D/heads.safetensors" "$NEXT"
python compare.py "$A" "$D/heads.safetensors" "$NEXT" --reversals
python replay.py "$QUALITY" "$A" "$NEXT" ordered
```

### Paired results, 28 December 2026

Keep the ordered model experimental. On 48 new GPT-authored pairs the original
reader got one pair entirely right and the ordered reader got 14. Each pair required
an exact highlight in one version and no highlights in the other. Both readers used
Balanced with minimum length off. The detector found all 48 active requests, up from
16. The status classifier kept 18, up from three. Selection dropped none of those.
The ordered reader also highlighted three withdrawn and two completed requests.
Only one of eight pairs that changed the speaker alone passed. These results combine
changes to the data and architecture. They cannot isolate either effect.

The earlier development sample shows a regression. At the 150-word minimum on
Balanced, 187 of 384 marks were supported, covering 187 of 1,173 facts. The original
reader covered 204. Obsolete marks fell from 128 to 124 but made up a larger share
of the output. The new heads take 352,388 bytes. Their SHA-256 is
`43556e43ee79e82dd6e3a6144c27fb52f4ddb389aa457d311d60a94cceb79854`.

A separate GPT author wrote 16 pairs with the exact same replies in reverse order.
The original reader got zero pairs right. The ordered reader got one right. It
segmented and proposed 15 active requests but kept only one. It also marked one
replaced request. Both independent sets are now exposed. Reserve fresh pairs for
any subsequent model comparison.
