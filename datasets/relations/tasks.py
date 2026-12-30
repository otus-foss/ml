"""Paired synthetic mail clauses. Brackets mark the evidence in each translation."""

LANGUAGES = ("en", "de", "fr", "it")
TIMES = ("08:15", "09:40", "11:30", "14:05", "16:45", "18:10")
NAMES = ("Sam", "Luca", "Noor", "Kim", "Alex", "Robin")
PROJECTS = ("Sol", "Pico", "Fjord", "Vela", "Arco", "Lago")
NUMBERS = ("3701", "3710", "3071", "3017", "3170", "3107")


def _translations(line):
    parts = line.split("|")
    if len(parts) != len(LANGUAGES):
        raise ValueError(line)
    return parts


def _render(template, entity, value):
    text = template.format(e=entity, v=value)
    before, after = text.split("[")
    span, rest = after.split("]")
    return before + span + rest, span


def _family(name, entities, values, active, closed, evidence):
    """Vary the referent independently of the message wording."""
    for language, start, end, *updates in zip(
        LANGUAGES, *map(_translations, (active, closed, *evidence.values())), strict=True
    ):
        for i, entity in enumerate(entities):
            other = entities[(i + 1) % len(entities)]
            value = values[i]
            changed = values[(i + 2) % len(values)]
            for kind, update in zip(evidence, updates, strict=True):
                label = kind.split("-")[0]
                old, old_span = _render(end if label == "reopens" else start, entity, value)
                refs = (entity,) if label == "unrelated" else (entity, other)
                for ref in refs:
                    new, new_span = _render(update, ref, changed if label == "replaces" else value)
                    related = ref == entity and label != "unrelated"
                    yield dict(
                        family="requests-" + name,
                        language=language,
                        old=old,
                        new=new,
                        label=label if related else "unrelated",
                        old_span=old_span,
                        new_span=new_span if related else "",
                    )


def rows():
    yield from _family(
        "pickup", NAMES, TIMES,
        "Please collect {e} at [{v}].|Bitte hol {e} um [{v}] ab.|Viens chercher {e} à [{v}].|Passa a prendere {e} alle [{v}].",
        "You [no longer need to collect] {e}.|Du [musst {e} nicht mehr abholen].|[Inutile de venir chercher] {e}.|[Non serve più andare a prendere] {e}.",
        {
            "confirms": "I'll collect {e} at [{v}].|Ich hole {e} um [{v}] ab.|Je viendrai chercher {e} à [{v}].|Passerò a prendere {e} alle [{v}].",
            "replaces": "I'll collect {e} at [{v}].|Ich hole {e} um [{v}] ab.|Je viendrai chercher {e} à [{v}].|Passerò a prendere {e} alle [{v}].",
            "cancels": "[No need to collect] {e} after all.|Du [brauchst {e} doch nicht abzuholen].|[Pas besoin de venir chercher] {e} finalement.|[Non occorre più andare a prendere] {e}.",
            "completes": "I [picked up] {e} at {v}.|Ich habe {e} um {v} [abgeholt].|[Je suis passé chercher] {e} à {v}.|[Ho preso] {e} alle {v}.",
            "reopens": "Please [collect {e} after all].|Bitte [hol {e} doch ab].|[Viens quand même chercher] {e}.|[Torna a prendere] {e}, per favore.",
            "unrelated": "I [haven't collected] {e} yet.|Ich habe {e} [noch nicht abgeholt].|Je [ne suis pas encore passé chercher] {e}.|[Non ho ancora preso] {e}.",
        },
    )
    yield from _family(
        "briefing", PROJECTS, TIMES,
        "The {e} briefing starts at [{v}].|Die Besprechung zu {e} beginnt um [{v}].|La réunion {e} commence à [{v}].|La riunione {e} inizia alle [{v}].",
        "The {e} briefing [is cancelled].|Die Besprechung zu {e} [fällt aus].|La réunion {e} [est annulée].|La riunione {e} [è annullata].",
        {
            "confirms": "We kept the {e} briefing at [{v}].|Für die Besprechung zu {e} bleibt es bei [{v}].|On maintient la réunion {e} à [{v}].|Confermiamo la riunione {e} alle [{v}].",
            "replaces": "We moved the {e} briefing to [{v}].|Wir haben die Besprechung zu {e} auf [{v}] verschoben.|On a décalé la réunion {e} à [{v}].|Abbiamo spostato la riunione {e} alle [{v}].",
            "cancels": "We've [called off] the {e} briefing.|Wir haben die Besprechung zu {e} [abgesagt].|On a [annulé] la réunion {e}.|Abbiamo [annullato] la riunione {e}.",
            "completes": "The {e} briefing [has ended].|Die Besprechung zu {e} [ist vorbei].|La réunion {e} [est terminée].|La riunione {e} [è finita].",
            "reopens": "The {e} briefing [is back on].|Die Besprechung zu {e} [findet doch statt].|La réunion {e} [aura finalement lieu].|La riunione {e} [si farà comunque].",
            "unrelated-quote": "Is the line [\"{e} briefing cancelled\"] from last week?|Stammt die Zeile [\"Besprechung zu {e} abgesagt\"] von letzter Woche?|La mention [\"réunion {e} annulée\"] date de la semaine dernière ?|La frase [\"riunione {e} annullata\"] risale alla scorsa settimana?",
            "unrelated-field": "Lunch after the {e} briefing costs [12 EUR].|Das Essen nach der Besprechung zu {e} kostet [12 EUR].|Le déjeuner après la réunion {e} coûte [12 EUR].|Il pranzo dopo la riunione {e} costa [12 EUR].",
        },
    )
    yield from _family(
        "signature", NUMBERS, NAMES,
        "Please have [{v}] sign form {e}.|Bitte lass Formular {e} von [{v}] unterschreiben.|Merci de faire signer le formulaire {e} par [{v}].|Fai firmare il modulo {e} a [{v}].",
        "Form {e} [needs no signature].|Formular {e} [braucht keine Unterschrift].|Le formulaire {e} [ne nécessite aucune signature].|Il modulo {e} [non richiede una firma].",
        {
            "confirms": "The signer for form {e} is [{v}].|Formular {e} unterschreibt [{v}].|La signature du formulaire {e} revient à [{v}].|Il modulo {e} lo firma [{v}].",
            "replaces": "The signer for form {e} is [{v}].|Formular {e} unterschreibt [{v}].|La signature du formulaire {e} revient à [{v}].|Il modulo {e} lo firma [{v}].",
            "cancels": "We [waived the signature] on form {e}.|Wir [verzichten auf die Unterschrift] für Formular {e}.|On [renonce à la signature] du formulaire {e}.|Abbiamo [tolto l'obbligo di firma] dal modulo {e}.",
            "completes": "{v} [signed] form {e}.|{v} hat Formular {e} [unterschrieben].|{v} [a signé] le formulaire {e}.|{v} [ha firmato] il modulo {e}.",
            "reopens": "Form {e} [needs a signature again].|Formular {e} [braucht wieder eine Unterschrift].|Il [faut de nouveau signer] le formulaire {e}.|Il modulo {e} [richiede di nuovo una firma].",
            "unrelated": "{v} [printed] form {e}.|{v} hat Formular {e} [ausgedruckt].|{v} [a imprimé] le formulaire {e}.|{v} [ha stampato] il modulo {e}.",
        },
    )
    yield from _family(
        "balance", NUMBERS, ("120", "310", "215", "150", "130", "210"),
        "Please pay [{v} EUR] for invoice {e}.|Bitte überweise [{v} EUR] für Rechnung {e}.|Merci de régler [{v} EUR] pour la facture {e}.|Paga [{v} EUR] per la fattura {e}.",
        "Invoice {e} [is paid in full].|Rechnung {e} [ist vollständig bezahlt].|La facture {e} [est soldée].|La fattura {e} [è saldata].",
        {
            "confirms": "The balance due on invoice {e} is [{v} EUR].|Für Rechnung {e} sind [{v} EUR] fällig.|Le solde dû pour la facture {e} est de [{v} EUR].|Il saldo dovuto per la fattura {e} è di [{v} EUR].",
            "replaces": "The balance due on invoice {e} is [{v} EUR].|Für Rechnung {e} sind [{v} EUR] fällig.|Le solde dû pour la facture {e} est de [{v} EUR].|Il saldo dovuto per la fattura {e} è di [{v} EUR].",
            "cancels": "We [voided] invoice {e}.|Wir haben Rechnung {e} [storniert].|Nous avons [annulé] la facture {e}.|Abbiamo [annullato] la fattura {e}.",
            "completes": "Your payment [cleared the balance] on invoice {e}.|Ihre Zahlung hat Rechnung {e} [ausgeglichen].|Votre paiement [a soldé] la facture {e}.|Il pagamento [ha saldato] la fattura {e}.",
            "reopens": "The bank reversal left invoice {e} [unpaid again].|Nach der Rückbuchung ist Rechnung {e} [wieder offen].|Après le rejet du paiement, la facture {e} [reste à régler].|Dopo lo storno, la fattura {e} [è di nuovo da pagare].",
            "unrelated-condition": "If the credit arrives, we [may void] invoice {e}.|Falls die Gutschrift eintrifft, [könnten wir Rechnung {e} stornieren].|Si l'avoir arrive, nous [pourrons annuler] la facture {e}.|Se arriva l'accredito, [potremmo annullare] la fattura {e}.",
            "unrelated-field": "The tax on invoice {e} is [18 EUR].|Die Steuer auf Rechnung {e} beträgt [18 EUR].|La taxe sur la facture {e} est de [18 EUR].|L'imposta sulla fattura {e} è di [18 EUR].",
        },
    )
    yield from _family(
        "proof", PROJECTS, ("B", "C", "D", "E", "F", "G"),
        "Please review [revision {v}] of the {e} brochure.|Bitte prüfe die [Fassung {v}] der Broschüre {e}.|Merci de relire la [version {v}] de la brochure {e}.|Controlla la [versione {v}] della brochure {e}.",
        "We [finished reviewing] the {e} brochure.|Die Prüfung der Broschüre {e} [ist abgeschlossen].|Nous avons [terminé la relecture] de la brochure {e}.|Abbiamo [finito di controllare] la brochure {e}.",
        {
            "confirms": "Please stick to [revision {v}] for the {e} review.|Bleib bei der Prüfung von {e} bitte bei [Fassung {v}].|Pour la relecture de {e}, garde bien la [version {v}].|Per il controllo di {e} usa sempre la [versione {v}].",
            "replaces": "Review [revision {v}] of {e} instead.|Prüfe stattdessen [Fassung {v}] von {e}.|Relis plutôt la [version {v}] de {e}.|Controlla invece la [versione {v}] di {e}.",
            "cancels": "[Skip the review] of the {e} brochure.|Die Prüfung der Broschüre {e} [entfällt].|[Laisse tomber la relecture] de la brochure {e}.|[Salta il controllo] della brochure {e}.",
            "completes": "I [finished reviewing] revision {v} of {e}.|Ich habe Fassung {v} von {e} [fertig geprüft].|[J'ai fini de relire] la version {v} de {e}.|[Ho finito di controllare] la versione {v} di {e}.",
            "reopens": "The new captions [require another review] of the {e} brochure.|Wegen der neuen Bildtexte [müssen wir die Broschüre {e} erneut prüfen].|Les nouvelles légendes [exigent une nouvelle relecture] de la brochure {e}.|Le nuove didascalie [richiedono un altro controllo] della brochure {e}.",
            "unrelated": "I [haven't finished reviewing] {e}.|Ich habe {e} [noch nicht fertig geprüft].|Je [n'ai pas fini de relire] {e}.|[Non ho finito di controllare] {e}.",
        },
    )
    yield from _family(
        "callback", NAMES, TIMES,
        "Call {e} by [{v}] today.|Ruf {e} heute bis [{v}] an.|Appelle {e} aujourd'hui avant [{v}].|Chiama {e} oggi entro le [{v}].",
        "I [withdrew the request to call] {e}.|Ich habe die [Bitte um einen Anruf bei {e} zurückgezogen].|[J'ai annulé la demande de rappel] pour {e}.|[Ho ritirato la richiesta di richiamare] {e}.",
        {
            "confirms": "The deadline to call {e} [hasn't changed from {v}].|Für den Anruf bei {e} [bleibt es bei {v}].|La limite pour appeler {e} [reste fixée à {v}].|Il termine per chiamare {e} [resta fissato alle {v}].",
            "replaces": "The new deadline to call {e} is [{v}].|Die neue Frist für den Anruf bei {e} endet um [{v}].|La nouvelle heure limite pour appeler {e} est [{v}].|Il nuovo termine per chiamare {e} è alle [{v}].",
            "cancels": "[Don't call] {e} after all.|[Ruf {e} doch nicht an].|Finalement, [n'appelle pas] {e}.|Alla fine [non chiamare] {e}.",
            "completes": "I [spoke to {e} on the phone].|Ich habe [mit {e} telefoniert].|[J'ai eu {e} au téléphone].|[Ho parlato con {e} al telefono].",
            "reopens": "I [need you to call {e} after all].|Du [musst {e} doch anrufen].|Finalement, [il faut bien appeler {e}].|Alla fine [devi chiamare {e}].",
            "unrelated-question": "Did you [call] {e}?|Hast du {e} [angerufen]?|Tu as [appelé] {e} ?|Hai [chiamato] {e}?",
            "unrelated-condition": "Only if the office closes, [skip the call] to {e}.|Nur falls das Büro schließt, [entfällt der Anruf] bei {e}.|Si le bureau ferme, [n'appelle pas] {e}.|Se l'ufficio chiude, [non chiamare] {e}.",
        },
    )
