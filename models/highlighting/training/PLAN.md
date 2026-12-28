# Measure the effect of encoder depth and sample size

Compare newly trained compact and medium classifiers on identical synthetic messages. A third compact classifier uses one quarter of the fitting messages and the same number of optimizer steps. The prior 11.75 MB student stays unchanged and supplies only its existing vocabulary. No earlier task-specific learned weights are reused.

## Inputs and freeze

Use only the architecture lead’s validated release. Check the manifest SHA-256 from the lead and all three file digests before use. File names determine roles. Verify disjoint families and IDs. Never use a label, author, identifier, language, candidate location or status as a predictive feature. Supplied exclusions remove text. If absent the existing cleaner infers them.

Use the four languages equally. Shuffle variants within each language and family by a fixed hash seed and traverse families in round-robin order. Interleave languages in groups of four. Within this order, add fit blocks of 512 until another would exceed the preset unique sentence-piece budget. Use at least the first block if available. Use up to 32,768 fit, 768 calibration and 1,536 development messages by default. If the release is late, reduce limits before running, based only on the remaining time and measured throughput. Pin all sample IDs and limits before fitting. Sample size is a variant count. Report both family and unique body counts.

Set seed 1729. Use the MIT-licensed local multilingual E5 small checkpoint at revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`. Take the first four or all twelve layers with identical pruned tokenizer and embeddings. Store 2D backbone weights in row-scaled INT8. Reconstruct FP32 for execution. A single pass can save the fourth and twelfth layer sentence vectors. Reuse only identical sentence text within one partition. Cal and dev vectors never set normalization.

## Learning and inference

1. Propose complete sentences from active text using the frozen segmenter. Encode each with the E5 query prefix. Do not split conditions to meet the budget. Abstain on oversize inputs.
2. Fit a 128-unit projection and identification head. An annotation teaches the identifier which sentences contain candidates. Unannotated text supplies background examples. A bidirectional GRU with 96 units per direction reads the sequence and classifies active, completed, withdrawn, ambiguous or irrelevant content. Partial or mixed training matches become ambiguous. This conservative rule can miss composite facts.
3. Multiply identification and active probabilities. Require identification at least 0.5 and active to be the highest status. Reuse the frozen selector in descending score order. Keep earlier choices while filling 5%, 8% and 10% integer budgets, with a maximum of four whole ranges in UTF-16. No text generation.

Only the new 181,446-parameter heads train. Hold initialization, batch size 64, AdamW schedule, loss and steps constant across arms. Choose the number of steps as six passes over the main fit size, rounded up and bounded to 300–1,400. A small arm therefore revisits its subset more often. There is no checkpoint selection on calibration or development.

## Measures and stopping

At 150 words and 8%, select each threshold on calibration alone from 0 through 1 in steps of 0.01. Require at least 20 marks and 95% precision. Maximize facts found, then minimize stale marks, then prefer higher precision and a higher threshold. If none qualify, use 0.50 for diagnosis and declare the target unmatched. Also report all arms at the common 0.50 cutoff. The target is a common precision floor. Never equate achieved precision, and report a comparison as unmatched if either arm misses the floor on calibration or development.

Freeze model hashes, thresholds, source, settings, environment and samples before development inference. Report complete supported phrases, covered and feasible facts, false alarms, candidate identification, per-status confusion, stale selections overlapping completed or withdrawn candidates, ambiguous marks, partial spans and exclusion leaks. Measure all seven minimums at three amounts, per-language and family counts, paired family resampling and changes between capacity and sample-size arms. A paired status diagnostic checks identical ordered phrases with reversed active and stale labels when both can fit individually. Differences elsewhere in the text may remain.

Require 95% precision, 60% recall and 95% abstention on negative messages at the primary setting. Require zero stale, partial and excluded selections across settings and no offset or nesting errors. Fewer than 50 eligible positive and 50 negative families per language is insufficient evidence. Automatic checks cannot establish semantic safety. Stop at development regardless of result. No independent evaluation, deployment or changes to the app.

See the [reproduction instructions](../README.md).
