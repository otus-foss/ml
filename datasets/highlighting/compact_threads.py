"""Print deterministic synthetic training threads as UTF-8 JSONL."""

import json
import random
import sys

LANGUAGES = ("en", "de", "fr", "it")
NAMES = ("Ruby", "Luca", "Nora", "Simon", "Ada", "Bruno", "Alex", "Noor")
PROJECTS = ("Aster", "Linus", "Lago", "Sole", "Pico", "Fjord", "Delta", "Vela")

# Each task has an imperative, an infinitive and a report of completion.
TOPICS = {
    "event": (
        (
            "The {p} workshop is in Bern.|Der Workshop {p} ist in Bern.|L'atelier {p} a lieu à Berne.|Il laboratorio {p} si tiene a Berna.",
            "{n} expects about {k} guests.|{n} rechnet mit etwa {k} Gästen.|{n} attend environ {k} invités.|{n} aspetta circa {k} ospiti.",
            "We have {k} seats in the front row.|In der ersten Reihe haben wir {k} Plätze.|On a {k} places au premier rang.|Ci sono {k} posti in prima fila.",
        ),
        (
            "print the badges/print the badges/I printed the badges|druck die Namensschilder/die Namensschilder drucken/Ich habe die Namensschilder gedruckt|imprime les badges/imprimer les badges/J'ai imprimé les badges|stampa i cartellini/stampare i cartellini/Ho stampato i cartellini",
            "book room {k}/book room {k}/I booked room {k}|buch Raum {k}/Raum {k} buchen/Ich habe Raum {k} gebucht|réserve la salle {k}/réserver la salle {k}/J'ai réservé la salle {k}|prenota la sala {k}/prenotare la sala {k}/Ho prenotato la sala {k}",
            "test the microphones/test the microphones/I tested the microphones|teste die Mikrofone/die Mikrofone testen/Ich habe die Mikrofone getestet|teste les micros/tester les micros/J'ai testé les micros|prova i microfoni/provare i microfoni/Ho provato i microfoni",
            "check the guest list/check the guest list/I checked the guest list|prüf die Gästeliste/die Gästeliste prüfen/Ich habe die Gästeliste geprüft|vérifie la liste des invités/vérifier la liste des invités/J'ai vérifié la liste des invités|controlla la lista degli ospiti/controllare la lista degli ospiti/Ho controllato la lista degli ospiti",
            "order lunch/order lunch/I ordered lunch|bestell das Mittagessen/das Mittagessen bestellen/Ich habe das Mittagessen bestellt|commande le déjeuner/commander le déjeuner/J'ai commandé le déjeuner|ordina il pranzo/ordinare il pranzo/Ho ordinato il pranzo",
        ),
    ),
    "publication": (
        (
            "{n} wrote the introduction.|{n} hat die Einleitung geschrieben.|{n} a écrit l'introduction.|{n} ha scritto l'introduzione.",
            "The {p} issue has {k} pages.|Die Ausgabe {p} hat {k} Seiten.|Le numéro {p} fait {k} pages.|Il numero {p} ha {k} pagine.",
            "The printer knows {n} well.|Die Druckerei kennt {n} gut.|L'imprimeur connaît bien {n}.|La tipografia conosce bene {n}.",
        ),
        (
            "review the captions/review the captions/I reviewed the captions|prüf die Bildtexte/die Bildtexte prüfen/Ich habe die Bildtexte geprüft|relis les légendes/relire les légendes/J'ai relu les légendes|rileggi le didascalie/rileggere le didascalie/Ho riletto le didascalie",
            "approve the cover/approve the cover/I approved the cover|gib das Titelbild frei/das Titelbild freigeben/Ich habe das Titelbild freigegeben|valide la couverture/valider la couverture/J'ai validé la couverture|approva la copertina/approvare la copertina/Ho approvato la copertina",
            "send the photos to {n}/send the photos to {n}/I sent the photos to {n}|schick die Fotos an {n}/die Fotos an {n} schicken/Ich habe die Fotos an {n} geschickt|envoie les photos à {n}/envoyer les photos à {n}/J'ai envoyé les photos à {n}|manda le foto a {n}/mandare le foto a {n}/Ho mandato le foto a {n}",
            "update the index/update the index/I updated the index|aktualisiere das Register/das Register aktualisieren/Ich habe das Register aktualisiert|mets à jour l'index/mettre à jour l'index/J'ai mis à jour l'index|aggiorna l'indice/aggiornare l'indice/Ho aggiornato l'indice",
            "translate the headline/translate the headline/I translated the headline|übersetz die Überschrift/die Überschrift übersetzen/Ich habe die Überschrift übersetzt|traduis le titre/traduire le titre/J'ai traduit le titre|traduci il titolo/tradurre il titolo/Ho tradotto il titolo",
        ),
    ),
    "trip": (
        (
            "{n} is coming from Basel.|{n} kommt aus Basel.|{n} vient de Bâle.|{n} arriva da Basilea.",
            "We're travelling in a group of {k}.|Wir reisen in einer Gruppe von {k} Personen.|On voyage en groupe de {k}.|Viaggiamo in un gruppo di {k} persone.",
            "The {p} hotel is near the station.|Das Hotel {p} liegt am Bahnhof.|L'hôtel {p} est près de la gare.|L'hotel {p} è vicino alla stazione.",
        ),
        (
            "reserve the seats/reserve the seats/I reserved the seats|reservier die Plätze/die Plätze reservieren/Ich habe die Plätze reserviert|réserve les places/réserver les places/J'ai réservé les places|prenota i posti/prenotare i posti/Ho prenotato i posti",
            "call the hotel/call the hotel/I called the hotel|ruf im Hotel an/im Hotel anrufen/Ich habe im Hotel angerufen|appelle l'hôtel/appeler l'hôtel/J'ai appelé l'hôtel|chiama l'hotel/chiamare l'hotel/Ho chiamato l'hotel",
            "confirm the departure time/confirm the departure time/I confirmed the departure time|bestätige die Abfahrtszeit/die Abfahrtszeit bestätigen/Ich habe die Abfahrtszeit bestätigt|confirme l'heure de départ/confirmer l'heure de départ/J'ai confirmé l'heure de départ|conferma l'ora di partenza/confermare l'ora di partenza/Ho confermato l'ora di partenza",
            "forward the tickets to {n}/forward the tickets to {n}/I forwarded the tickets to {n}|leite die Tickets an {n} weiter/die Tickets an {n} weiterleiten/Ich habe die Tickets an {n} weitergeleitet|transfère les billets à {n}/transférer les billets à {n}/J'ai transféré les billets à {n}|inoltra i biglietti a {n}/inoltrare i biglietti a {n}/Ho inoltrato i biglietti a {n}",
            "print the route map/print the route map/I printed the route map|druck den Streckenplan/den Streckenplan drucken/Ich habe den Streckenplan gedruckt|imprime le plan du trajet/imprimer le plan du trajet/J'ai imprimé le plan du trajet|stampa la mappa del percorso/stampare la mappa del percorso/Ho stampato la mappa del percorso",
        ),
    ),
    "shipment": (
        (
            "The {p} order fills {k} boxes.|Die Bestellung {p} füllt {k} Kartons.|La commande {p} remplit {k} cartons.|L'ordine {p} riempie {k} scatole.",
            "{n} works at the depot.|{n} arbeitet im Lager.|{n} travaille au dépôt.|{n} lavora al deposito.",
            "The goods are in aisle {k}.|Die Ware liegt in Gang {k}.|La marchandise est dans l'allée {k}.|La merce è nella corsia {k}.",
        ),
        (
            "weigh the boxes/weigh the boxes/I weighed the boxes|wieg die Kartons/die Kartons wiegen/Ich habe die Kartons gewogen|pèse les cartons/peser les cartons/J'ai pesé les cartons|pesa le scatole/pesare le scatole/Ho pesato le scatole",
            "check the address/check the address/I checked the address|prüf die Adresse/die Adresse prüfen/Ich habe die Adresse geprüft|vérifie l'adresse/vérifier l'adresse/J'ai vérifié l'adresse|controlla l'indirizzo/controllare l'indirizzo/Ho controllato l'indirizzo",
            "sign the delivery note/sign the delivery note/I signed the delivery note|unterschreib den Lieferschein/den Lieferschein unterschreiben/Ich habe den Lieferschein unterschrieben|signe le bon de livraison/signer le bon de livraison/J'ai signé le bon de livraison|firma la bolla di consegna/firmare la bolla di consegna/Ho firmato la bolla di consegna",
            "book a courier/book a courier/I booked a courier|bestell einen Kurier/einen Kurier bestellen/Ich habe einen Kurier bestellt|réserve un coursier/réserver un coursier/J'ai réservé un coursier|prenota un corriere/prenotare un corriere/Ho prenotato un corriere",
            "send the invoice to {n}/send the invoice to {n}/I sent the invoice to {n}|schick die Rechnung an {n}/die Rechnung an {n} schicken/Ich habe die Rechnung an {n} geschickt|envoie la facture à {n}/envoyer la facture à {n}/J'ai envoyé la facture à {n}|manda la fattura a {n}/mandare la fattura a {n}/Ho mandato la fattura a {n}",
        ),
    ),
}

TIMES = (
    "today/heute/aujourd'hui/oggi",
    "tomorrow/morgen/demain/domani",
    "before lunch/vor dem Mittagessen/avant le déjeuner/prima di pranzo",
    "by Friday/bis Freitag/d'ici vendredi/entro venerdì",
    "this week/diese Woche/cette semaine/questa settimana",
    "by {h}/bis {h} Uhr/avant {h}/entro le {h}",
)
REQUEST = (
    "Please {i} {t}.|Bitte {i}.|Merci de {v} {t}.|Puoi {v} {t}?",
    "Can you {v} {t}?|Kannst du {t} {v}?|Tu peux {v} {t} ?|Riesci a {v} {t}?",
    "{I}.|{I}.|{I}.|{I}.",
    "Could you {v}?|Könntest du {v}?|Pourrais-tu {v} ?|Potresti {v}?",
    "I need you to {v} {t}.|Du müsstest {t} {v}.|Il faudrait que tu puisses {v} {t}.|Ho bisogno che sia tu a {v} {t}.",
    "{T}, please {i}.|Würdest du bitte {t} {v}?|{T}, tu peux {v} ?|{T}, per favore, {i}.",
    "Will you {v}, please?|Magst du bitte {v}?|{I}, s'il te plaît.|{I}, per favore.",
)
CANCEL = (
    "No need to {v}.|Du musst {obj} nicht mehr {verb}.|Pas besoin de {v}.|Non serve più {v}.",
    "You no longer have to {v}.|Du musst {obj} doch nicht {verb}.|Finalement, inutile de {v}.|Alla fine non devi più {v}.",
    "Please don't {v} after all.|Bitte nicht {v}.|On renonce à l'idée de {v}.|Lascia perdere l'idea di {v}.",
)
COMPLETE = (
    "{done}.|{done}.|{done}.|{done}.",
    "{done} myself.|{done}.|{done} moi-même.|{done} io.",
)
OPEN = (
    "I still need you to {v}.|Du musst noch {v}.|Il faut encore {v}.|Devi ancora {v}.",
    "Did you manage to {v}?|Konntest du schon {v}?|Tu as pu {v} ?|Hai già potuto {v}?",
    "Please remember to {v}.|Denk bitte dran, du musst noch {v}.|Pense à {v}.|Ricordati di {v}.",
)
REOPEN = (
    "Actually, please {i} after all.|Du musst jetzt doch {v}.|Finalement, merci de {v} quand même.|Alla fine devi comunque {v}.",
    "Change of plans. Can you {v} as originally agreed?|Planänderung. Kannst du wie geplant {v}?|On revient au plan initial. Tu peux {v} ?|Torniamo al piano iniziale. Puoi {v}?",
)
REPLACE = (
    "Instead, please {i}.|Kannst du stattdessen {v}?|À la place, peux-tu {v} ?|Puoi invece {v}?",
    "Could you {v} instead?|Du müsstest stattdessen {v}.|Tu pourrais plutôt {v} ?|Potresti piuttosto {v}?",
)


def initial(s):
    return s[0].upper() + s[1:]


def examples(language, topic, rng, single):
    index = LANGUAGES.index(language)
    context, tasks = TOPICS[topic]
    fields = dict(n=rng.choice(NAMES), p=rng.choice(PROJECTS), k=rng.randrange(12, 48))

    def local(line):
        return line.split("|")[index].format(**fields)

    def sentence(choices, task):
        imperative, verb, done = task.split("/")
        time = rng.choice(TIMES).split("/")[index].format(h=f"{rng.randrange(10, 19)}:00")
        obj, _, last = verb.rpartition(" ")
        result = rng.choice(choices).split("|")[index].format(
            i=imperative, I=initial(imperative), v=verb, done=done, t=time, T=initial(time),
            obj=obj, verb=last,
        )
        if language == "fr" and verb[0] in "aeiou":
            return result.replace("de " + verb, "d'" + verb)
        return result

    count = rng.randint(1, 3)
    *asked, spare, other = map(local, rng.sample(tasks, count + 2))
    focus = rng.choice(asked)
    requests = {task: sentence(REQUEST, task) for task in asked}
    body = list(requests.values())
    background = list(map(local, rng.sample(context, rng.randint(1, 2))))
    mode = rng.choice(("reopen", "replace", "other", "status"))
    if mode != "replace" and rng.random() < 0.4:
        background.append(sentence(COMPLETE, other))
    rng.shuffle(body)
    for line in background:
        body.insert(rng.randrange(len(body) + 1), line)
    closed = set()
    separator = rng.choice((" ", " ", "\n", "\n\n"))

    def row(replies, obsolete):
        return {
            "lang": language,
            "text": separator.join(body),
            "later": replies,
            "gold": [s for s in body if s in requests.values() and s not in obsolete],
            "stale": [s for s in body if s in obsolete],
            "family": f"compact-{topic}",
        }

    if single:
        pos = rng.randrange(body.index(requests[focus]) + 1, len(body) + 1)
        correction = [sentence(CANCEL, focus)]
        closed.add(requests[focus])
        if count < 3 and rng.random() < 0.75:
            requests[spare] = sentence(REPLACE, spare)
            correction.append(requests[spare])
        body[pos:pos] = correction
        yield row([], closed)
        return

    prefix = []
    for task in asked:
        if task == focus or rng.random() < 0.5:
            continue
        update = rng.choice((OPEN, CANCEL, COMPLETE))
        prefix.append(sentence(update, task))
        if update != OPEN:
            closed.add(requests[task])

    # A pair differs only in the update to the focus task. Sometimes the
    # same status wording refers to a different task in the control.
    split = rng.randrange(len(prefix) + 1)
    prefix, suffix = prefix[:split], prefix[split:]
    if mode == "reopen":
        prefix.insert(rng.randrange(len(prefix) + 1), sentence(CANCEL, focus))
        active = sentence(REOPEN, focus)
        inactive = sentence(CANCEL, focus)
    elif mode == "other":
        template = (rng.choice(COMPLETE + CANCEL),)
        active = sentence(template, spare)
        inactive = sentence(template, focus)
    else:
        active = sentence(OPEN, focus)
        if mode == "replace":
            replacement = sentence(REPLACE, other)
            active = sentence(CANCEL, spare) + " " + replacement
            inactive = sentence(CANCEL, focus) + " " + replacement
        else:
            inactive = sentence(rng.choice((COMPLETE, CANCEL)), focus)

    pair = [
        row(prefix + [active] + suffix, closed),
        row(prefix + [inactive] + suffix, closed | {requests[focus]}),
    ]
    rng.shuffle(pair)
    yield from pair


def rows():
    rng = random.Random(42378)
    seen = set()
    groups = []
    for language in LANGUAGES:
        for topic in TOPICS:
            for i in range(288):
                while True:
                    group = list(examples(language, topic, rng, single=i < 64))
                    body = group[0]["text"]
                    if body not in seen:
                        seen.add(body)
                        groups.append(group)
                        break
    rng.shuffle(groups)
    for group in groups:
        yield from group


if __name__ == "__main__":
    for record in rows():
        sys.stdout.buffer.write((json.dumps(record, ensure_ascii=False) + "\n").encode())
