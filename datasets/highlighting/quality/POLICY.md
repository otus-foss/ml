# Split policy for the highlighting comparison

Set before opening any author rows or model results. Input comes only from the ten named scale generators with a matching READY digest. Hold out each generator in full. Preserve the original records, including the source field `split=train`. The file name determines the role.

* Development uses household and corrections for an everyday topic and a topic with status changes. If a shard is missing or entirely quarantined, replace it in order with travel, orders, community, social or deadlines.
* Calibration uses meetings. Require at least one message with gold and one without at 150 active words or more in each language after quarantine. If unavailable or missing a cell, try community, social, orders, travel, deadlines, resolved, household and corrections in that order, skipping development generators. If none qualify, stop publication. Report the cell counts even when the split passes.
* Fit uses every other accepted generator. Only fit may train weights. Use calibration for thresholds and development for comparison. Never feed annotations, IDs, family, source or status into the model.

Require complete inputs by default. Only an explicit partial run can omit missing shards, and must record every omission. Reject unverified shards. Quarantine invalid rows, all repeated IDs and conflicting annotations. Keep one equivalent copy per normalized body within a generator. Quarantine cross-generator copies, digit-masked token matches and near copies with Jaccard similarity at least 0.75 on sets of consecutive four-word sequences. Quarantine matching contexts with at least 20 words left after masking all candidates across generators. Apply these rules before assigning roles. Report repeated templates and candidate text separately.

Never rebalance based on the observed model results. Preserve author data and pin the source bytes, tools and published files. No independent evaluation material enters this work.
