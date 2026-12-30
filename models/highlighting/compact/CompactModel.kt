package com.otusfoss.mail.feature.read.domain

/** OCH2 stores a big-endian veto threshold followed by three signed weight vectors. */
internal class CompactModel(private val bytes: ByteArray) {
    init {
        require(bytes.size == 6 + WIDTH * 3 && bytes.take(4) == "OCH2".encodeToByteArray().toList())
    }

    private val threshold = (bytes[4].toInt() and 255) * 256 + (bytes[5].toInt() and 255)

    private fun sum(head: Int, proposal: Proposal): Int =
        proposal.features.sumOf { bytes[6 + head * WIDTH + it].toInt() }

    fun score(proposals: List<Proposal>): List<Phrase> = proposals.mapNotNull { proposal ->
        if (sum(0, proposal) < 0 || sum(1, proposal) < threshold) return@mapNotNull null
        // Preserve Mail's selector while keeping all survivors above its lexical cutoff.
        val score = 1100 + WIDTH * 128 + sum(2, proposal)
        Phrase(proposal.phrase.range, proposal.phrase.words, score)
    }
}
