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
