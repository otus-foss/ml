# Contextual model reproduction

The [experiment plan](PLAN.md) defines the comparison. The compact baseline came from [the earlier scale experiment](../training/PLAN.md). Fit, calibration and development each use exactly the earlier sample IDs. The split checker verifies every file against the generated release manifest. After checking hashes, identity and family separation, the training scripts use fit rows only. All input is synthetic.

## Input and language layers

The existing four-layer encoder comes from intfloat/multilingual-e5-small at revision `614241f622f53c4eeff9890bdc4f31cfecc418b3` under the MIT license. Both compact models share the vocabulary and initial encoder weights. The contextual model does not reuse the old classifier.

The frozen segmenter proposes whole sentences. A proposal can lose its bullet, list number or terminal punctuation. If that edit would cut through a protected range or leave less than two words, the model keeps the original sentence. Nonselectable fragments still supply context. No model receives a label, candidate offset, language tag, identifier or previous message as a feature. Supplied exclusion ranges remove text before encoding.

The first two frozen layers read the current message in 510-piece windows with 64 pieces of overlap. Each input piece contributes once after merging. The model keeps four ordered mean vectors for each segment. Short segments can reuse pieces. The next two pretrained layers attend across all segments at once. The model abstains above 4,096 pieces or 128 segments, with no truncation to fit. Every usable fit message fit a single window. A fixture tests the overlap path.

The network predicts which segments contain requests or facts. Its estimate of request order sums predicted probabilities before and after each segment. A separate attention step uses those estimates and relative distance to connect each proposal to context. The status classes are active, completed, withdrawn, ambiguous and irrelevant. The model ranks a span by detection probability times active probability. It requires detection at least 0.5 and active as the most likely status. The same selector preserves earlier ranges when increasing the word budget from 5% to 8% to 10%.

## Fitting

Each epoch uses 11,991 messages. The same 297 messages as before failed the two-word minimum budget. Pairing prefers two requests with exactly reversed statuses in the same order, language and family. Remaining matches can share a single phrase that changes between current and obsolete. No message enters two pairs. The 835 double and 1,502 single pairs yield 3,172 comparisons. Another 7,317 messages enter individually. Differences elsewhere in the paired texts can remain.

The loss trains detection and status separately. It also rewards a higher active logit relative to the other classes for a current phrase than for an obsolete one, both within a message and across pairs. AdamW updates 3,548,928 pretrained parameters and 299,882 new parameters. The layer and head peak learning rates are 0.00006 and 0.0008. Each of the 5,041 updates uses up to 24 messages. The generated epoch log records changes to both pretrained query projections, optimization loss and matched training choices. Those counts include training dropout.

The export keeps the lower two layers as supplied and quantizes the adapted encoder matrices to signed INT8 with one FP32 scale per row. It retains the classifier in FP32 and expands encoder matrices to FP32 on load. Package bytes count only the standalone weights, tokenizer and choice file. The Python runtime and imported segmentation libraries are separate.

See the [reproduction instructions](../README.md).
