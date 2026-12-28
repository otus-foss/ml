"""Synthetic diagnostic pairs. Brackets mark the evidence in each clause."""

from collections.abc import Iterator

_LANGUAGES = ("en", "de", "fr", "it")

_CASES = {
    "budget": (
        (
            "The budget meeting starts at [14:30].",
            "Die Budgetrunde beginnt um [14:30 Uhr].",
            "La réunion budgétaire commence à [14 h 30].",
            "La riunione sul bilancio inizia alle [14:30].",
        ),
        (
            "confirms",
            "We're keeping [14:30] for the budget meeting.",
            "Für die Budgetrunde bleibt es bei [14:30 Uhr].",
            "On garde [14 h 30] pour la réunion budgétaire.",
            "Per la riunione sul bilancio restano confermate le [14:30].",
        ),
        (
            "replaces",
            "We've pushed the budget meeting back to [15:10].",
            "Wir haben die Budgetrunde auf [15:10 Uhr] verschoben.",
            "On a décalé la réunion budgétaire à [15 h 10].",
            "Abbiamo spostato la riunione sul bilancio alle [15:10].",
        ),
        (
            "cancels",
            "The budget meeting [is off].",
            "Die Budgetrunde [fällt aus].",
            "La réunion budgétaire est [annulée].",
            "La riunione sul bilancio è [annullata].",
        ),
        (
            "unrelated",
            "Could we push the budget meeting back to 15:10?",
            "Könnten wir die Budgetrunde auf 15:10 Uhr verschieben?",
            "On pourrait décaler la réunion budgétaire à 15 h 10 ?",
            "Possiamo spostare la riunione sul bilancio alle 15:10?",
        ),
        (
            "unrelated",
            "We've pushed the budget training session back to 15:10.",
            "Wir haben die Budgetschulung auf 15:10 Uhr verschoben.",
            "On a décalé la formation sur le budget à 15 h 10.",
            "Abbiamo spostato il corso sul bilancio alle 15:10.",
        ),
    ),
    "boarding": (
        (
            "Board flight ZQ417 at gate [C19].",
            "Flug ZQ417 startet an Gate [C19].",
            "Pour le vol ZQ417, embarquez porte [C19].",
            "Per il volo ZQ417, imbarcatevi al gate [C19].",
        ),
        (
            "replaces",
            "Use [D2] instead of C19 for ZQ417.",
            "Für ZQ417 gilt jetzt [D2] statt C19.",
            "Pour ZQ417, rendez-vous porte [D2] au lieu de C19.",
            "Per ZQ417 recatevi al gate [D2] anziché al C19.",
        ),
        (
            "confirms",
            "ZQ417 is still boarding at [C19].",
            "Für ZQ417 bleibt es bei Gate [C19].",
            "L'embarquement du vol ZQ417 se fait toujours porte [C19].",
            "L'imbarco di ZQ417 resta al gate [C19].",
        ),
        (
            "cancels",
            "The airline [cancelled] ZQ417.",
            "Die Fluggesellschaft hat ZQ417 [gestrichen].",
            "La compagnie a [annulé] le vol ZQ417.",
            "La compagnia ha [cancellato] il volo ZQ417.",
        ),
        (
            "unrelated",
            "Use D2 instead of C19 for ZQ471.",
            "Für ZQ471 gilt jetzt D2 statt C19.",
            "Pour ZQ471, rendez-vous porte D2 au lieu de C19.",
            "Per ZQ471 recatevi al gate D2 anziché al C19.",
        ),
        (
            "unrelated",
            "ZQ417 could switch to D2 if the bridge fails.",
            "Bei einem Defekt der Fluggastbrücke könnte ZQ417 zu D2 wechseln.",
            "En cas de panne de la passerelle, ZQ417 pourrait passer en D2.",
            "Se il pontile si guasta, ZQ417 potrebbe passare al D2.",
        ),
    ),
    "transfer": (
        (
            "Please pay [CHF 86] against invoice R-580.",
            "Bitte überweisen Sie [86 CHF] für Rechnung R-580.",
            "Merci de régler [86 CHF] pour la facture R-580.",
            "Versi [86 CHF] per la fattura R-580.",
        ),
        (
            "completes",
            "Your transfer for R-580 [cleared in full].",
            "Ihre Überweisung für R-580 ist [vollständig eingegangen].",
            "Nous avons [reçu la totalité du virement] pour R-580.",
            "Abbiamo [ricevuto l'intero bonifico] per R-580.",
        ),
        (
            "replaces",
            "After the credit, you owe [CHF 68] on R-580.",
            "Nach der Gutschrift sind für R-580 noch [68 CHF] offen.",
            "Après déduction de l'avoir, il reste [68 CHF] à payer sur R-580.",
            "Dopo l'accredito restano da pagare [68 CHF] per R-580.",
        ),
        (
            "cancels",
            "We've [voided] invoice R-580.",
            "Wir haben Rechnung R-580 [storniert].",
            "Nous avons [annulé] la facture R-580.",
            "Abbiamo [annullato] la fattura R-580.",
        ),
        (
            "unrelated",
            "Your transfer for R-508 cleared in full.",
            "Ihre Überweisung für R-508 ist vollständig eingegangen.",
            "Nous avons reçu la totalité du virement pour R-508.",
            "Abbiamo ricevuto l'intero bonifico per R-508.",
        ),
        (
            "unrelated",
            "The bank hasn't confirmed receipt of the transfer for R-580.",
            "Die Bank hat den Eingang der Überweisung für R-580 nicht bestätigt.",
            "La banque n'a pas confirmé la réception du virement pour R-580.",
            "La banca non ha confermato la ricezione del bonifico per R-580.",
        ),
    ),
    "deposit": (
        (
            "We [refunded] the studio deposit.",
            "Wir haben die Kaution fürs Atelier [zurückgezahlt].",
            "Nous avons [remboursé] la caution de l'atelier.",
            "Abbiamo [rimborsato] la cauzione dello studio.",
        ),
        (
            "reopens",
            "The studio refund bounced back, so [send us your new bank details].",
            "Die Atelierkaution kam zurück, bitte [schick uns deine neue Bankverbindung].",
            "Le remboursement de l'atelier nous est revenu, [envoyez vos nouvelles coordonnées bancaires].",
            "Il rimborso dello studio è tornato indietro, [inviaci le nuove coordinate bancarie].",
        ),
        (
            "confirms",
            "I can see [the studio refund] in my account.",
            "Ich sehe [die Rückzahlung fürs Atelier] auf meinem Konto.",
            "Je vois [le remboursement de l'atelier] sur mon compte.",
            "Vedo [il rimborso dello studio] sul mio conto.",
        ),
        (
            "reopens",
            "The bank reversed the studio refund and we [owe you the deposit again].",
            "Die Bank hat die Erstattung fürs Atelier rückgängig gemacht, wir [schulden dir die Kaution wieder].",
            "La banque a annulé le remboursement de l'atelier, nous [vous devons à nouveau la caution].",
            "La banca ha stornato il rimborso dello studio e [ti dobbiamo di nuovo la cauzione].",
        ),
        (
            "unrelated",
            "If the studio refund bounces back, send us your new bank details.",
            "Falls die Atelierkaution zurückkommt, schick uns deine neue Bankverbindung.",
            "Si le remboursement de l'atelier nous revient, envoyez vos nouvelles coordonnées bancaires.",
            "Se il rimborso dello studio torna indietro, inviaci le nuove coordinate bancarie.",
        ),
        (
            "unrelated",
            "The garage refund bounced back, so send us your new bank details.",
            "Die Garagenkaution kam zurück, bitte schick uns deine neue Bankverbindung.",
            "Le remboursement du garage nous est revenu, envoyez vos nouvelles coordonnées bancaires.",
            "Il rimborso del garage è tornato indietro, inviaci le nuove coordinate bancarie.",
        ),
    ),
    "proof": (
        (
            "Please [send the cover proof] by noon.",
            "Bitte [schick den Korrekturabzug fürs Cover] bis Mittag.",
            "Merci de [m'envoyer l'épreuve de la couverture] avant midi.",
            "Per favore, [inviami la bozza della copertina] entro mezzogiorno.",
        ),
        (
            "completes",
            "I've [attached the cover proof].",
            "Ich habe [den Korrekturabzug fürs Cover angehängt].",
            "J'ai [joint l'épreuve de la couverture].",
            "Ho [allegato la bozza della copertina].",
        ),
        (
            "cancels",
            "We [no longer need the cover proof].",
            "Wir [brauchen den Korrekturabzug fürs Cover nicht mehr].",
            "Nous [n'avons plus besoin de l'épreuve de la couverture].",
            "La bozza della copertina [non ci serve più].",
        ),
        (
            "replaces",
            "Send [the spine proof instead of the cover proof].",
            "Schick [statt des Covers den Korrekturabzug für den Buchrücken].",
            "Envoie [l'épreuve du dos à la place de celle de la couverture].",
            "Invia [la bozza del dorso anziché quella della copertina].",
        ),
        (
            "unrelated",
            'The sample reply reads "I\'ve attached the cover proof".',
            'Im Antwortmuster steht "Ich habe den Korrekturabzug fürs Cover angehängt".',
            "Le modèle de réponse indique « Je joins l'épreuve de la couverture ».",
            "La risposta di esempio dice «Ho allegato la bozza della copertina».",
        ),
        (
            "unrelated",
            "I haven't attached the cover proof yet.",
            "Ich habe den Korrekturabzug fürs Cover noch nicht angehängt.",
            "Je n'ai pas encore joint l'épreuve de la couverture.",
            "Non ho ancora allegato la bozza della copertina.",
        ),
    ),
    "repair": (
        (
            "We've [closed] repair ticket K71.",
            "Wir haben die Reparaturanfrage K71 [geschlossen].",
            "Nous avons [clos] le dossier de réparation K71.",
            "Abbiamo [chiuso] la pratica di riparazione K71.",
        ),
        (
            "reopens",
            "Repair K71 is [back in the queue].",
            "Reparatur K71 steht [wieder auf der Warteliste].",
            "La réparation K71 est [de nouveau en attente].",
            "La riparazione K71 è [di nuovo in coda].",
        ),
        (
            "confirms",
            "Ticket K71 [remains closed] after our review.",
            "Nach unserer Prüfung [bleibt K71 geschlossen].",
            "Après vérification, le dossier K71 [reste clos].",
            "Dopo la verifica la pratica K71 [rimane chiusa].",
        ),
        (
            "reopens",
            "We've [resumed work] under K71 after the fault returned.",
            "Nach dem erneuten Ausfall [arbeiten wir wieder an K71].",
            "La panne est revenue et nous avons [repris les travaux] sous K71.",
            "Il guasto si è ripresentato e abbiamo [ripreso i lavori] sulla pratica K71.",
        ),
        (
            "unrelated",
            "Repair K17 is back in the queue.",
            "Reparatur K17 steht wieder auf der Warteliste.",
            "La réparation K17 est de nouveau en attente.",
            "La riparazione K17 è di nuovo in coda.",
        ),
        (
            "unrelated",
            "Would you like us to reopen K71?",
            "Sollen wir K71 wieder öffnen?",
            "Souhaitez-vous que nous rouvrions K71 ?",
            "Vuoi che riapriamo la pratica K71?",
        ),
    ),
    "outbound": (
        (
            "The outbound flight to Bari is [cancelled].",
            "Der Hinflug nach Bari ist [gestrichen].",
            "Le vol aller pour Bari est [annulé].",
            "Il volo di andata per Bari è [cancellato].",
        ),
        (
            "reopens",
            "The airline has [reinstated] the outbound flight to Bari.",
            "Die Airline hat den Hinflug nach Bari [wieder in den Flugplan aufgenommen].",
            "La compagnie a [rétabli] le vol aller pour Bari.",
            "La compagnia ha [ripristinato] il volo di andata per Bari.",
        ),
        (
            "confirms",
            "The cancellation of the outbound flight to Bari [still stands].",
            "Die Streichung des Hinflugs nach Bari [bleibt bestehen].",
            "L'annulation du vol aller pour Bari est [maintenue].",
            "La cancellazione del volo di andata per Bari è [confermata].",
        ),
        (
            "reopens",
            "Our original outbound flight to Bari [will fly after all].",
            "Unser ursprünglicher Hinflug nach Bari [findet doch statt].",
            "Notre vol aller initial pour Bari [aura finalement lieu].",
            "Il nostro volo di andata originale per Bari [partirà dopotutto].",
        ),
        (
            "unrelated",
            "The airline has reinstated the return flight from Bari.",
            "Die Airline hat den Rückflug aus Bari wieder in den Flugplan aufgenommen.",
            "La compagnie a rétabli le vol retour de Bari.",
            "La compagnia ha ripristinato il volo di ritorno da Bari.",
        ),
        (
            "unrelated",
            "The airline is considering reinstating the outbound flight to Bari.",
            "Die Airline erwägt, den Hinflug nach Bari wieder in den Flugplan aufzunehmen.",
            "La compagnie envisage de rétablir le vol aller pour Bari.",
            "La compagnia sta valutando se ripristinare il volo di andata per Bari.",
        ),
    ),
    "keys": (
        (
            "Please [leave the shop keys] at reception.",
            "Bitte [gib die Ladenschlüssel] am Empfang ab.",
            "Merci de [déposer les clés du magasin] à l'accueil.",
            "Per favore, [lascia le chiavi del negozio] alla reception.",
        ),
        (
            "completes",
            "Reception [signed for the shop keys] an hour ago.",
            "Der Empfang hat vor einer Stunde [den Erhalt der Ladenschlüssel quittiert].",
            "L'accueil a [signé le reçu pour les clés du magasin] il y a une heure.",
            "Un'ora fa la reception ha [firmato la ricevuta per le chiavi del negozio].",
        ),
        (
            "replaces",
            "Leave the shop keys [with the caretaker instead].",
            "Gib die Ladenschlüssel [stattdessen beim Hausmeister ab].",
            "Dépose plutôt les clés du magasin [chez le gardien].",
            "Lascia invece le chiavi del negozio [al custode].",
        ),
        (
            "cancels",
            "[Don't drop off the shop keys] after all.",
            "[Gib die Ladenschlüssel doch nicht ab].",
            "Finalement, [ne dépose pas les clés du magasin].",
            "Alla fine [non lasciare le chiavi del negozio].",
        ),
        (
            "unrelated",
            "Reception signed for the shop invoices an hour ago.",
            "Der Empfang hat vor einer Stunde den Erhalt der Ladenrechnungen quittiert.",
            "L'accueil a signé le reçu pour les factures du magasin il y a une heure.",
            "Un'ora fa la reception ha firmato la ricevuta per le fatture del negozio.",
        ),
        (
            "unrelated",
            "I can drop off the shop keys if I get there in time.",
            "Ich kann die Ladenschlüssel abgeben, falls ich rechtzeitig ankomme.",
            "Je peux déposer les clés du magasin si j'arrive à temps.",
            "Posso lasciare le chiavi del negozio se arrivo in tempo.",
        ),
    ),
    "walkthrough": (
        (
            "The site visit is booked for [Thursday].",
            "Die Baustellenbesichtigung ist für [Donnerstag] gebucht.",
            "La visite du chantier est prévue [jeudi].",
            "Il sopralluogo in cantiere è fissato per [giovedì].",
        ),
        (
            "completes",
            "We [finished the site visit] this morning.",
            "Wir haben die [Baustellenbesichtigung heute Morgen abgeschlossen].",
            "Nous avons [terminé la visite du chantier] ce matin.",
            "Abbiamo [concluso il sopralluogo in cantiere] stamattina.",
        ),
        (
            "cancels",
            "The foreman [called off] Thursday's site visit.",
            "Der Polier hat die Baustellenbesichtigung am Donnerstag [abgesagt].",
            "Le chef de chantier a [annulé] la visite du chantier de jeudi.",
            "Il capocantiere ha [annullato] il sopralluogo di giovedì.",
        ),
        (
            "replaces",
            "The site visit is now on [Friday], one day later.",
            "Die Baustellenbesichtigung findet einen Tag später am [Freitag] statt.",
            "La visite du chantier est reportée d'un jour, à [vendredi].",
            "Il sopralluogo in cantiere slitta di un giorno, a [venerdì].",
        ),
        (
            "unrelated",
            "We finished planning the site visit this morning.",
            "Wir haben die Planung der Baustellenbesichtigung heute Morgen abgeschlossen.",
            "Nous avons terminé la préparation de la visite du chantier ce matin.",
            "Abbiamo concluso la pianificazione del sopralluogo in cantiere stamattina.",
        ),
        (
            "unrelated",
            "I heard a rumour that Thursday's site visit might be off.",
            "Angeblich fällt die Baustellenbesichtigung am Donnerstag vielleicht aus.",
            "Il paraît que la visite du chantier de jeudi pourrait être annulée.",
            "Si dice che il sopralluogo di giovedì potrebbe saltare.",
        ),
    ),
    "debit": (
        (
            "The direct debit for May's rent is [pending].",
            "Die Lastschrift für die Maimiete ist [noch offen].",
            "Le prélèvement du loyer de mai est [en attente].",
            "L'addebito dell'affitto di maggio è [in sospeso].",
        ),
        (
            "completes",
            "May's rent [has left my account].",
            "Die Maimiete [ist von meinem Konto abgebucht worden].",
            "Le loyer de mai [a été débité de mon compte].",
            "L'affitto di maggio [è stato addebitato sul mio conto].",
        ),
        (
            "cancels",
            "I [revoked] the direct debit for May's rent.",
            "Ich habe die Lastschrift für die Maimiete [widerrufen].",
            "J'ai [annulé] le prélèvement du loyer de mai.",
            "Ho [revocato] l'addebito dell'affitto di maggio.",
        ),
        (
            "confirms",
            "The bank still lists May's rent debit as [pending].",
            "Die Bank führt die Lastschrift für die Maimiete weiterhin als [offen].",
            "La banque affiche toujours le prélèvement du loyer de mai [en attente].",
            "La banca indica ancora l'addebito dell'affitto di maggio come [in sospeso].",
        ),
        (
            "unrelated",
            "June's rent has left my account.",
            "Die Junimiete ist von meinem Konto abgebucht worden.",
            "Le loyer de juin a été débité de mon compte.",
            "L'affitto di giugno è stato addebitato sul mio conto.",
        ),
        (
            "unrelated",
            "The bank lets you revoke a pending direct debit for rent.",
            "Die Bank erlaubt den Widerruf einer offenen Lastschrift für die Miete.",
            "La banque permet d'annuler un prélèvement de loyer en attente.",
            "La banca consente di revocare un addebito dell'affitto in sospeso.",
        ),
    ),
}


def _clause(marked: str) -> tuple[str, str]:
    if "[" not in marked:
        return marked, ""
    prefix, remainder = marked.split("[")
    span, suffix = remainder.split("]")
    return prefix + span + suffix, span


def rows() -> Iterator[dict[str, str]]:
    for family, (earlier, *variants) in _CASES.items():
        for label, *later in variants:
            for language, left, right in zip(_LANGUAGES, earlier, later, strict=True):
                old, old_span = _clause(left)
                new, new_span = _clause(right)
                yield {
                    "family": f"challenge-{family}",
                    "language": language,
                    "old": old,
                    "new": new,
                    "label": label,
                    "old_span": old_span,
                    "new_span": new_span,
                }
