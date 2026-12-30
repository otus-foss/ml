package com.otusfoss.mail.feature.read.domain

import java.io.File
import java.util.Base64
import kotlinx.coroutines.runBlocking

private fun decode(value: String) = String(Base64.getDecoder().decode(value), Charsets.UTF_8)

private fun List<HighlightRange>.encode() = joinToString(",") { "${it.start}:${it.endExclusive}" }

private fun Proposal.encode() =
    "${phrase.range.start}:${phrase.range.endExclusive}:${features.joinToString(",")}"

private fun HighlightBody.select(phrases: List<Phrase>, words: Int) =
    listOf(8, 15, 25).map { cap ->
        val ranges = phrases.selectPhrases(text, words, cap)
        byChunk(listOf(text), ranges)?.singleOrNull().orEmpty().encode()
    }

fun main(args: Array<String>) = runBlocking {
    require(args.size <= 1)
    val model = args.firstOrNull()?.let { CompactModel(File(it).readBytes()) }
    for (line in System.`in`.bufferedReader().lineSequence()) {
        val fields = line.split('\t')
        val body = listOf(decode(fields.first())).highlightBody()
        val input = body?.prepareText()
        if (input == null) {
            println("0")
            continue
        }
        val replies = fields.drop(1).map(::decode)
        val start = System.nanoTime()
        val proposals = body.proposals(input, replies)
        if (model == null) {
            println("${input.words}\t" + proposals.joinToString("\t") { it.encode() })
        } else {
            val scored = model.score(proposals)
            val nanos = System.nanoTime() - start
            val baseline = body.select(proposals.map { it.phrase }, input.words)
            val candidate = body.select(scored, input.words)
            println((listOf(input.words, nanos) + baseline + candidate).joinToString("\t"))
        }
    }
}
