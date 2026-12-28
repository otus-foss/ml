"""Synthetic updates about travel, deliveries and bookings.

Keep whole families together when splitting. Brackets identify the evidence
in each translation.
"""

LANGUAGES = ("en", "de", "fr", "it")

# A reference pair differs in one digit. Vary times in both directions.
VALUES = (
    ("4921", "4927", "08:15", "10:50", "B12", "A17"),
    ("8035", "8036", "13:40", "12:25", "D23", "D32"),
    ("6570", "6579", "17:05", "18:10", "A09", "F39"),
    ("3768", "3760", "20:30", "19:55", "E71", "C71"),
    ("9184", "9185", "11:20", "07:45", "G28", "B02"),
    ("2147", "2142", "16:00", "16:15", "C63", "C65"),
    ("5632", "5638", "09:35", "09:20", "F04", "F40"),
    ("7493", "7491", "14:55", "15:05", "H92", "H29"),
)

# Each block opens with a fact. A cancellation becomes the earlier fact
# for the subsequent reopening. Unmarked clauses carry no new evidence.
SCENARIOS = {
    "flight": """
active|Flight ZN{id} leaves at [{t}].|Flug ZN{id} startet um [{t}].|Le vol ZN{id} part à [{t}].|Il volo ZN{id} parte alle [{t}].
confirms|Departure for ZN{id} is at [{t}].|Abflug für ZN{id} ist um [{t}].|Départ du vol ZN{id} à [{t}].|Partenza del volo ZN{id} alle [{t}].
replaces|Departure for ZN{id} is at [{u}].|Abflug für ZN{id} ist um [{u}].|Départ du vol ZN{id} à [{u}].|Partenza del volo ZN{id} alle [{u}].
replaces|ZN{id} now departs at [{u}] instead of {t}.|ZN{id} startet jetzt um [{u}] statt um {t}.|ZN{id} part désormais à [{u}] au lieu de {t}.|ZN{id} parte ora alle [{u}] anziché alle {t}.
cancels|The airline [cancelled] flight ZN{id}.|Die Fluggesellschaft hat Flug ZN{id} [gestrichen].|La compagnie a [annulé] le vol ZN{id}.|La compagnia ha [cancellato] il volo ZN{id}.
confirmed_cancel|The cancellation of ZN{id} [still stands].|Die Streichung von ZN{id} [bleibt bestehen].|L'annulation de ZN{id} [est maintenue].|La cancellazione di ZN{id} [resta valida].
reopens|Flight ZN{id} is [back on the schedule] for {t}.|Flug ZN{id} [steht wieder im Flugplan] für {t}.|Le vol ZN{id} de {t} est [rétabli].|Il volo ZN{id} delle {t} è stato [ripristinato].
completes|Flight ZN{id} [took off] at {t}.|Flug ZN{id} ist um {t} [gestartet].|Le vol ZN{id} a [décollé] à {t}.|Il volo ZN{id} è [decollato] alle {t}.
unrelated|Arrival for ZN{id} is at {u}.|Ankunft für ZN{id} ist um {u}.|Arrivée du vol ZN{id} à {u}.|Arrivo del volo ZN{id} alle {u}.
unrelated|If the fog persists, ZN{id} may depart at {u}.|Bei anhaltendem Nebel könnte ZN{id} um {u} starten.|Si le brouillard persiste, ZN{id} pourrait partir à {u}.|Se persiste la nebbia, ZN{id} potrebbe partire alle {u}.
""",
    "train": """
active|Train VK{id} stops at platform [{x}].|Zug VK{id} hält an Gleis [{x}].|Le train VK{id} s'arrête voie [{x}].|Il treno VK{id} ferma al binario [{x}].
confirms|The board still shows [{x}] for train VK{id}.|Die Anzeige zeigt für Zug VK{id} weiterhin [{x}] an.|Le tableau indique toujours [{x}] pour le train VK{id}.|Il tabellone indica ancora [{x}] per il treno VK{id}.
replaces|For train VK{id}, use platform [{y}] instead of {x}.|Für Zug VK{id} bitte Gleis [{y}] statt {x} nutzen.|Pour le train VK{id}, prenez la voie [{y}] au lieu de {x}.|Per il treno VK{id} usate il binario [{y}] invece di {x}.
cancels|Train VK{id} [will skip this stop].|Zug VK{id} [hält hier nicht].|Le train VK{id} [ne desservira pas cet arrêt].|Il treno VK{id} [non farà questa fermata].
confirmed_cancel|As announced, VK{id} [will not stop here].|Wie angekündigt [hält VK{id} hier nicht].|Comme prévu, VK{id} [ne s'arrêtera pas ici].|Come annunciato, VK{id} [non fermerà qui].
reopens|The stop for train VK{id} has been [reinstated].|Der Halt von Zug VK{id} [findet wieder statt].|L'arrêt du train VK{id} est [rétabli].|La fermata del treno VK{id} è stata [ripristinata].
completes|Train VK{id} has [already stopped] at platform {x}.|Zug VK{id} hat [bereits an Gleis {x} gehalten].|Le train VK{id} [a déjà marqué l'arrêt] voie {x}.|Il treno VK{id} [ha già effettuato la fermata] al binario {x}.
unrelated|The connecting train for VK{id} stops at platform {y}.|Der Anschlusszug für VK{id} hält an Gleis {y}.|Le train en correspondance avec VK{id} s'arrête voie {y}.|Il treno in coincidenza con VK{id} ferma al binario {y}.
unrelated|The notice "VK{id} will skip this stop" is a translation exercise.|Der Hinweis "VK{id} hält hier nicht" ist eine Übersetzungsübung.|L'avis "VK{id} ne desservira pas cet arrêt" est un exercice de traduction.|L'avviso "VK{id} non farà questa fermata" è un esercizio di traduzione.
""",
    "courier": """
active|The courier will collect parcel BX{id} at [{t}].|Der Kurier holt Paket BX{id} um [{t}] ab.|Le coursier récupérera le colis BX{id} à [{t}].|Il corriere ritirerà il pacco BX{id} alle [{t}].
confirms|We have booked collection of BX{id} for [{t}].|Wir haben die Abholung von BX{id} für [{t}] gebucht.|Nous avons réservé l'enlèvement de BX{id} pour [{t}].|Abbiamo prenotato il ritiro di BX{id} per le [{t}].
replaces|We have booked collection of BX{id} for [{u}].|Wir haben die Abholung von BX{id} für [{u}] gebucht.|Nous avons réservé l'enlèvement de BX{id} pour [{u}].|Abbiamo prenotato il ritiro di BX{id} per le [{u}].
cancels|We [called off] the pickup for BX{id}.|Wir haben die Abholung von BX{id} [abgesagt].|Nous avons [annulé] l'enlèvement de BX{id}.|Abbiamo [annullato] il ritiro di BX{id}.
confirmed_cancel|The pickup for BX{id} [remains cancelled].|Die Abholung von BX{id} [bleibt abgesagt].|L'enlèvement de BX{id} [reste annulé].|Il ritiro di BX{id} [resta annullato].
reopens|The pickup for BX{id} is [back on] for {t}.|Die Abholung von BX{id} ist für {t} [wieder eingeplant].|L'enlèvement de BX{id} est [de nouveau prévu] à {t}.|Il ritiro di BX{id} è [di nuovo in programma] alle {t}.
completes|The courier [collected] BX{id} at {u}.|Der Kurier hat BX{id} um {u} [abgeholt].|Le coursier a [récupéré] BX{id} à {u}.|Il corriere ha [ritirato] BX{id} alle {u}.
unrelated|We have booked delivery of BX{id} for {u}.|Wir haben die Zustellung von BX{id} für {u} gebucht.|Nous avons réservé la livraison de BX{id} pour {u}.|Abbiamo prenotato la consegna di BX{id} per le {u}.
unrelated|The courier has not collected BX{id} yet.|Der Kurier hat BX{id} noch nicht abgeholt.|Le coursier n'a pas encore récupéré BX{id}.|Il corriere non ha ancora ritirato BX{id}.
""",
    "locker": """
active|Parcel PL{id} is due in locker [{x}].|Paket PL{id} soll in Fach [{x}] kommen.|Le colis PL{id} doit arriver dans le casier [{x}].|Il pacco PL{id} è previsto nello scomparto [{x}].
confirms|Locker [{x}] remains assigned to PL{id}.|Fach [{x}] bleibt für PL{id} reserviert.|Le casier [{x}] reste attribué à PL{id}.|Lo scomparto [{x}] resta assegnato a PL{id}.
replaces|We reassigned PL{id} from locker {x} to [{y}].|Wir haben PL{id} von Fach {x} auf Fach [{y}] umgebucht.|Nous avons réaffecté PL{id} du casier {x} au casier [{y}].|Abbiamo spostato l'assegnazione di PL{id} dallo scomparto {x} allo scomparto [{y}].
cancels|PL{id} [will no longer go to a locker].|PL{id} [kommt in kein Paketfach mehr].|PL{id} [ne sera plus livré en consigne].|PL{id} [non verrà più consegnato in un armadietto].
confirmed_cancel|Locker delivery for PL{id} [is still off].|Für PL{id} ist die Fachzustellung [weiterhin gestrichen].|La livraison en consigne de PL{id} [reste annulée].|La consegna in armadietto di PL{id} [resta annullata].
reopens|We [reinstated locker delivery] for PL{id}.|Wir haben für PL{id} die [Fachzustellung wieder aktiviert].|Nous avons [rétabli la livraison en consigne] pour PL{id}.|Abbiamo [riattivato la consegna in armadietto] per PL{id}.
completes|We [placed] PL{id} in locker {x}.|Wir haben PL{id} in Fach {x} [hinterlegt].|Nous avons [déposé] PL{id} dans le casier {x}.|Abbiamo [depositato] PL{id} nello scomparto {x}.
unrelated|Use locker {y} for returns on PL{id}.|Für Rücksendungen zu PL{id} bitte Fach {y} nutzen.|Pour retourner PL{id}, utilisez le casier {y}.|Per il reso di PL{id} usa lo scomparto {y}.
unrelated|If locker {x} is full, PL{id} might go to {y}.|Falls Fach {x} voll ist, könnte PL{id} in Fach {y} kommen.|Si le casier {x} est plein, PL{id} pourrait aller dans le casier {y}.|Se lo scomparto {x} è pieno, PL{id} potrebbe andare nello scomparto {y}.
""",
    "table": """
active|Reservation TB{id} is for table [{x}].|Reservierung TB{id} gilt für Tisch [{x}].|La réservation TB{id} concerne la table [{x}].|La prenotazione TB{id} è per il tavolo [{x}].
confirms|Table [{x}] is yours under TB{id}.|Tisch [{x}] ist unter TB{id} für Sie reserviert.|La table [{x}] vous est réservée sous la référence TB{id}.|Il tavolo [{x}] è riservato a voi con il codice TB{id}.
replaces|Table [{y}] is yours under TB{id}.|Tisch [{y}] ist unter TB{id} für Sie reserviert.|La table [{y}] vous est réservée sous la référence TB{id}.|Il tavolo [{y}] è riservato a voi con il codice TB{id}.
cancels|We [cancelled booking TB{id}].|Wir haben [Buchung TB{id} storniert].|Nous avons [annulé la réservation TB{id}].|Abbiamo [annullato la prenotazione TB{id}].
confirmed_cancel|We confirm [the cancellation of TB{id}].|Wir bestätigen [die Stornierung von TB{id}].|Nous confirmons [l'annulation de TB{id}].|Confermiamo [la cancellazione di TB{id}].
reopens|We [restored booking TB{id}] for table {x}.|Wir haben die Reservierung TB{id} für Tisch {x} [wiederhergestellt].|Nous avons [rétabli la réservation TB{id}] pour la table {x}.|Abbiamo [ripristinato la prenotazione TB{id}] per il tavolo {x}.
completes|We [seated the party] for TB{id} at table {x}.|Wir haben die Gäste für TB{id} [an Tisch {x} platziert].|Nous avons [installé le groupe] de la réservation TB{id} à la table {x}.|Abbiamo [fatto accomodare il gruppo] di TB{id} al tavolo {x}.
unrelated|The waiting area for TB{id} is near table {y}.|Der Wartebereich für TB{id} liegt bei Tisch {y}.|La zone d'attente pour TB{id} se trouve près de la table {y}.|L'area di attesa per TB{id} si trova vicino al tavolo {y}.
unrelated|The guest asked "Could we cancel TB{id}?"|Der Gast fragte "Könnten wir TB{id} stornieren?"|Le client a demandé "Pourrions-nous annuler TB{id} ?"|Il cliente ha chiesto "Potremmo annullare TB{id}?"
""",
    "shuttle": """
active|Hotel shuttle SH{id} will pick you up at [{t}].|Der Hotelbus SH{id} holt Sie um [{t}] ab.|La navette SH{id} de l'hôtel passera vous prendre à [{t}].|La navetta SH{id} dell'hotel passerà a prendervi alle [{t}].
confirms|Your pickup time for SH{id} has [not changed from {t}].|Die Abholzeit für SH{id} [bleibt bei {t}].|L'heure de prise en charge pour SH{id} [reste fixée à {t}].|L'orario di prelievo per SH{id} [resta fissato alle {t}].
replaces|The driver for SH{id} will pick you up at [{u}], not {t}.|Der Fahrer von SH{id} holt Sie um [{u}] ab, nicht um {t}.|Le chauffeur de SH{id} passera à [{u}] et non à {t}.|L'autista di SH{id} passerà alle [{u}] e non alle {t}.
cancels|Your pickup on SH{id} [will not take place].|Ihre Abholung mit SH{id} [entfällt].|Votre prise en charge par SH{id} [n'aura pas lieu].|Il servizio di prelievo SH{id} [non avrà luogo].
confirmed_cancel|Your pickup on SH{id} [is still cancelled].|Ihre Abholung mit SH{id} [bleibt abgesagt].|Votre prise en charge par SH{id} [reste annulée].|Il servizio di prelievo SH{id} [resta annullato].
reopens|Your driver for SH{id} [will pick you up after all].|Ihr Fahrer für SH{id} [holt Sie doch wie gebucht ab].|Votre chauffeur pour SH{id} [viendra finalement vous chercher comme prévu].|L'autista di SH{id} [verrà a prendervi come previsto dopo tutto].
completes|SH{id} [picked you up] at {t}.|SH{id} hat Sie um {t} [abgeholt].|SH{id} [vous a pris en charge] à {t}.|SH{id} [è passata a prendervi] alle {t}.
unrelated|Your return pickup on SH{id} is at {u}.|Für die Rückfahrt mit SH{id} ist die Abholung um {u}.|La prise en charge du retour avec SH{id} est à {u}.|Il prelievo per il ritorno con SH{id} è alle {u}.
unrelated|The driver for SH{id} did not promise a pickup at {u}.|Der Fahrer von SH{id} hat keine Abholung um {u} zugesagt.|Le chauffeur de SH{id} n'a pas promis de passer à {u}.|L'autista di SH{id} non ha promesso di passare alle {u}.
""",
}


def _clause(template, reference, values):
    text = template.format(id=reference, **values)
    if "[" not in text:
        return text, ""
    before, marked = text.split("[")
    span, after = marked.split("]")
    return before + span + after, span


def rows():
    """Yield matched pairs and single-digit reference mismatches."""
    for name, scenario in SCENARIOS.items():
        templates = [line.split("|") for line in scenario.strip().splitlines()]
        facts = {label: texts for label, *texts in templates if label in ("active", "cancels")}
        for index, (reference, other, t, u, x, y) in enumerate(VALUES):
            values = {"t": t, "u": u, "x": x, "y": y}
            for position, (label, *translations) in enumerate(templates[1:]):
                prior = facts["cancels" if label in ("reopens", "confirmed_cancel") else "active"]
                if label == "confirmed_cancel":
                    label = "confirms"
                for language, earlier, later in zip(LANGUAGES, prior, translations, strict=True):
                    old, old_span = _clause(earlier, reference, values)
                    new, new_span = _clause(later, reference, values)
                    pair = dict(
                        family=f"logistics-{name}", language=language,
                        old=old, old_span=old_span, new=new, new_span=new_span, label=label,
                    )
                    yield pair
                    if label != "unrelated" and (index + position) % 3 == 0:
                        # Alternate which side uses the nearby reference.
                        if index % 2:
                            old, old_span = _clause(earlier, other, values)
                        else:
                            new, _ = _clause(later, other, values)
                        yield dict(pair, old=old, old_span=old_span, new=new, new_span="", label="unrelated")
