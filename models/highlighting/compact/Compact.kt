package com.otusfoss.mail.feature.read.domain

import com.otusfoss.mail.core.text.folded

// The first head sees only the candidate. Context can veto it but cannot propose text.
internal const val WIDTH = 480
internal const val LOCAL = 256
private const val WINDOW = 8
private val tokens = Regex("""[\p{L}\p{N}]+""")
private val ignore = "this that then from with your will have please about there pour dans avec vous merci bitte eine einer einem nicht sono della degli delle alla anche noch schon".split(" ").toSet()
private val cues = listOf(
    ACTION, REQUEST, IMPERATIVE, MUST, DEADLINE, CLOCK, CHANGE, CONDITION, NEGATED, SCHEDULE, MONEY, STATUS, DIRECT,
    Regex("""\d"""), Regex("""\?"""),
    Regex("""\b(i|we|ich|wir|je|nous|io|noi)\b"""),
    Regex("""\b(urgent|asap|today|tonight|heute|dringend|vite|oggi|subito|demain|tomorrow|morgen|domani)\b"""),
    Regex("""\b(only if|unless|except|nur wenn|ausser|sauf|seulement si|solo se|tranne)\b"""),
    Regex("""\b(ignore|cancel\w*|withdraw\w*|scrap|disregard|forget|no longer|no need|never mind|off the table|skip|drop|vergiss|entfall\w*|entfallt|hinfallig|abgesagt|storn\w*|nicht mehr|annul\w*|inutile|laisse tomber|plus besoin|oublie\w*|ignora\w*|non serve|lascia perdere|niente piu)\b"""),
    Regex("""\b(done|already|received|sorted|handled|finished|i sent|i paid|completed|erledigt|bereits|erhalten|geschickt|deja|recu|fait|envoye|fatto|gia|ricevuto|inviato|pagato)\b"""),
    Regex("""\b(instead|correction|actually|replace\w*|moved|changed|new time|stattdessen|korrektur|verschoben|jetzt|rectificatif|plutot|remplace\w*|decale\w*|invece|rettifica|sposta\w*)\b"""),
    Regex("""\b(still|unchanged|as planned|remains|stand\w*|weiterhin|wie geplant|bleibt|toujours|maintenu\w*|comme prevu|ancora|rimane|come previsto)\b"""),
    Regex("""\b(maybe|might|perhaps|example|tentative|discuss|proposed|draft|vielleicht|beispiel|entwurf|peut.etre|exemple|proposition|forse|esempio|bozza)\b"""),
    Regex("""\b(all|both|everything|alle\w*|beide\w*|tout\w*|deux|tutt\w*|entramb\w*)\b"""),
    Regex("""\b(first|erst\w*|premier\w*|prim\w*)\b"""),
    Regex("""\b(last|second|letzt\w*|zweit\w*|dernier\w*|deuxieme|second\w*|ultim\w*)\b"""),
    Regex("""\b(offer|sale|discount|shop|newsletter|coupon|deal|unsubscribe|rabatt|angebot|abmelden|offre|promo|desabonner|sconto|saldi|offerta)\b"""),
    Regex("""\b(thanks|thank|regards|cheers|danke|grusse|merci|cordialement|grazie|saluti)\b"""),
    Regex("""\b(by|before|until|due|bis|vor|spatestens|avant|entro|prima)\b"""),
    Regex("""\b(again|reopen\w*|reinstate\w*|back on|doch|wieder|finalement|a nouveau|di nuovo|riprend\w*)\b"""),
)

private class Segment(val text: String) {
    val bits = cues.map { it.containsMatchIn(text) }
    val terms = tokens.findAll(text).map { it.value }.filter { it.length >= 4 && it !in ignore }.toSet()
    fun matches(other: Segment) = terms.count { it in other.terms }
}

private fun BooleanArray.put(offset: Int, flags: List<Boolean>) {
    flags.forEachIndexed { i, value -> this[offset + i] = value }
}

private fun BooleanArray.local(phrase: Phrase, segment: Segment, index: Int, count: Int) {
    this[0] = true
    put(1, segment.bits)
    put(32, listOf(index == 0, index == count - 1, count == 1, segment.text.startsWith("-"), segment.text.endsWith("?")))
    listOf(4, 8, 12, 18, 25).forEachIndexed { i, n -> this[40+i] = phrase.words <= n }
    listOf(-3000, -1500, 0, 600, 1100, 1800, 3000, 5000).forEachIndexed { i, n -> this[48+i] = phrase.score >= n }
    for (i in 0..5) for (j in 0..15) this[56+i*16+j] = segment.bits[i] && segment.bits[j]
    // Fixed vocabulary cost even when a word has never appeared in training.
    segment.terms.forEach { this[152 + it.hashCode().mod(LOCAL - 152)] = true }
}

private fun BooleanArray.context(offset: Int, other: Segment?, current: Segment) {
    if (other == null) return
    put(offset, other.bits)
    val shared = current.matches(other)
    this[offset+30] = true
    this[offset+31] = shared > 0
    this[offset+32] = shared > 1
    for (i in 18..29) this[offset+33+i-18] = shared > 0 && other.bits[i]
}

internal class Proposal(val phrase: Phrase, val features: IntArray)

internal suspend fun HighlightBody.proposals(input: HighlightText, later: List<String>): List<Proposal> {
    val candidates = phrases(input)
    if (candidates.isEmpty()) return emptyList()
    val parts = input.sentences.map { Segment(text.substring(it.start, it.endExclusive).folded()) }
    val replies = later.takeLast(WINDOW).map { Segment(it.take(2048).folded()) }
    var index = 0
    return candidates.mapIndexed { n, phrase ->
        while (input.sentences[index].endExclusive <= phrase.range.start) index++
        val current = parts[index]
        val flags = BooleanArray(WIDTH)
        flags.local(phrase, current, index, parts.size)
        flags.context(256, parts.getOrNull(index - 1), current)
        flags.context(301, parts.getOrNull(index + 1), current)
        flags.context(346, replies.lastOrNull(), current)
        val follow = parts.subList(index + 1, minOf(parts.size, index + 1 + WINDOW)) + replies
        val linked = follow.lastOrNull { current.matches(it) > 0 }
        flags.context(391, linked, current)
        val latest = replies.lastOrNull()
        flags.put(436, listOf(n == 0, n == candidates.lastIndex, candidates.size == 1, replies.size > 1))
        if (latest != null) {
            val addressed = latest.bits[23] || (latest.bits[24] && n == 0) ||
                (latest.bits[25] && n == candidates.lastIndex)
            for (i in 18..29) {
                flags[440+i-18] = latest.bits[i] && addressed
                flags[452+i-18] = latest.bits[i] && candidates.size == 1
                flags[464+i-18] = latest.bits[i] && linked == latest
            }
        }
        Proposal(phrase, flags.indices.filter { flags[it] }.toIntArray())
    }
}
