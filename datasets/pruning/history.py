"""Synthetic correspondence where the same checklist has different live items."""

from random import Random

LANGUAGES = ("en", "de", "fr", "it")

# Each row gives a request, a first-person reply and the reason for the request.
SCENES = {
    "gallery": (
        "Send the photo credits for {x}|I've sent the photo credits for {x}.|We have room for two more pieces in the catalogue.",
        "Schick die Bildnachweise für {x}|Ich habe die Bildnachweise für {x} geschickt.|Im Katalog ist noch Platz für zwei Werke.",
        "Envoie les crédits photo pour {x}|J'ai envoyé les crédits photo pour {x}.|Il reste de la place pour deux œuvres au catalogue.",
        "Invia i crediti fotografici per {x}|Ho inviato i crediti fotografici per {x}.|Nel catalogo c'è ancora spazio per due opere.",
    ),
    "school": (
        "Sign the consent form for {x}|I've signed the consent form for {x}.|The school sent a separate form for each child.",
        "Unterschreib die Einwilligung für {x}|Ich habe die Einwilligung für {x} unterschrieben.|Die Schule hat für jedes Kind ein eigenes Formular geschickt.",
        "Signe l'autorisation pour {x}|J'ai signé l'autorisation pour {x}.|L'école a envoyé une autorisation par enfant.",
        "Firma il modulo di consenso per {x}|Ho firmato il modulo di consenso per {x}.|La scuola ha mandato un modulo per ogni bambino.",
    ),
    "studio": (
        "Export a stereo mix of {x}|I exported a stereo mix of {x}.|The engineer has the original tracks.",
        "Exportiere eine Stereomischung von {x}|Ich habe die Stereomischung von {x} exportiert.|Die Originalspuren liegen im Studio.",
        "Exporte le mix stéréo de {x}|J'ai exporté le mix stéréo de {x}.|Le studio a les pistes originales.",
        "Esporta il mix stereo di {x}|Ho esportato il mix stereo di {x}.|Lo studio ha già le tracce originali.",
    ),
    "pets": (
        "Pick up the food for {x}|I've picked up the food for {x}.|There are two bags at the vet's with names on them.",
        "Hol das Futter für {x} ab|Ich habe das Futter für {x} abgeholt.|Beim Tierarzt stehen zwei Tüten mit Namen drauf.",
        "Passe prendre les croquettes de {x}|J'ai récupéré les croquettes de {x}.|Il y a deux sacs étiquetés chez le vétérinaire.",
        "Ritira le crocchette per {x}|Ho ritirato le crocchette per {x}.|Dal veterinario ci sono due sacchi con i nomi sopra.",
    ),
    "grants": (
        "Check the budget for {x}|I checked the budget for {x}.|The committee wants figures for each project separately.",
        "Prüfe das Budget für {x}|Ich habe das Budget für {x} geprüft.|Der Ausschuss möchte die Zahlen für jedes Projekt einzeln sehen.",
        "Vérifie le budget du projet {x}|J'ai vérifié le budget du projet {x}.|Le comité veut un budget par projet.",
        "Controlla il budget del progetto {x}|Ho controllato il budget del progetto {x}.|Il comitato vuole cifre separate per ogni progetto.",
    ),
    "garden": (
        "Water plot {x}|I've watered plot {x}.|The sprinklers are still broken in our corner of the garden.",
        "Gieß das Beet {x}|Ich habe das Beet {x} gegossen.|Bei uns im Garten sind die Sprinkler noch kaputt.",
        "Arrose la parcelle {x}|J'ai arrosé la parcelle {x}.|Les arroseurs sont toujours en panne de notre côté du jardin.",
        "Annaffia la parcella {x}|Ho annaffiato la parcella {x}.|Gli irrigatori nella nostra parte dell'orto sono ancora guasti.",
    ),
    "repairs": (
        "Replace the lock on cabinet {x}|I've replaced the lock on cabinet {x}.|The new locks are in the workshop.",
        "Tausch das Schloss an Schrank {x} aus|Ich habe das Schloss an Schrank {x} ausgetauscht.|Die neuen Schlösser liegen in der Werkstatt.",
        "Change la serrure du casier {x}|J'ai changé la serrure du casier {x}.|Les nouvelles serrures sont à l'atelier.",
        "Cambia la serratura dell'armadietto {x}|Ho cambiato la serratura dell'armadietto {x}.|Le nuove serrature sono in officina.",
    ),
    "archive": (
        "Scan the negatives in box {x}|I scanned the negatives in box {x}.|The scanner is free all week.",
        "Scanne die Negative in Kiste {x}|Ich habe die Negative in Kiste {x} gescannt.|Der Scanner ist die ganze Woche frei.",
        "Numérise les négatifs de la boîte {x}|J'ai numérisé les négatifs de la boîte {x}.|Le scanner est libre toute la semaine.",
        "Scansiona i negativi nella scatola {x}|Ho scansionato i negativi nella scatola {x}.|Lo scanner è libero tutta la settimana.",
    ),
    "design": (
        "Review the type choices for {x}|I reviewed the type choices for {x}.|The two concepts use different fonts.",
        "Prüfe die Schriftauswahl für {x}|Ich habe die Schriftauswahl für {x} geprüft.|Die beiden Entwürfe verwenden unterschiedliche Schriften.",
        "Vérifie le choix des polices pour {x}|J'ai vérifié le choix des polices pour {x}.|Les deux maquettes utilisent des polices différentes.",
        "Verifica la scelta dei caratteri per {x}|Ho verificato la scelta dei caratteri per {x}.|Le due proposte usano caratteri diversi.",
    ),
    "theatre": (
        "Mend the costume for {x}|I've mended the costume for {x}.|The cast left the costumes backstage.",
        "Flicke das Kostüm für {x}|Ich habe das Kostüm für {x} geflickt.|Die Kostüme hängen hinter der Bühne.",
        "Répare le costume de {x}|J'ai réparé le costume de {x}.|La troupe a laissé les costumes en coulisses.",
        "Ripara il costume di {x}|Ho riparato il costume di {x}.|La compagnia ha lasciato i costumi dietro le quinte.",
    ),
}

NAMES = "Ruby Leo Yuki Nina Tom Oscar Julie Sam Luca Anna Nora Lina Max Milo".split()
TITLES = "Riva Sora Vega Stella Terra Cielo Nova Aria Faro Seta Vento Vela Nido Giada".split()
CODES = "A12 A21 B12 B21 C17 C71 C19 D19 D91 D17 E12 E21 E19 F12".split()

# The old checklist explicitly defers to the conversation. A fresh request could
# otherwise reopen a task that a previous message reported as complete.
COPY = {
    "list": (
        "Here's the original list. Only the items still open in our exchange apply.",
        "Hier ist die ursprüngliche Liste. Es gilt nur, was nach unserem Austausch noch offen ist.",
        "Voici la liste initiale. Seuls les points encore en suspens après nos échanges restent à faire.",
        "Ecco la lista originale. Restano da fare solo le cose ancora aperte dopo il nostro scambio.",
    ),
    "todo": (
        "Could you take care of these two things?",
        "Kannst du dich um diese beiden Dinge kümmern?",
        "Tu peux t'occuper de ces deux points ?",
        "Puoi occuparti di queste due cose?",
    ),
    "dates": (" by {day}", " bis {day}", " avant {day}", " entro {day}"),
    "days": (
        "Monday Tuesday Wednesday Thursday Friday Saturday Sunday",
        "Montag Dienstag Mittwoch Donnerstag Freitag Samstag Sonntag",
        "lundi mardi mercredi jeudi vendredi samedi dimanche",
        "lunedì martedì mercoledì giovedì venerdì sabato domenica",
    ),
    "cancel": (
        "Drop the task for {x}. We no longer need it.",
        "Streich den Punkt für {x}. Den brauchen wir nicht mehr.",
        "Tu peux laisser tomber la tâche pour {x}. Plus besoin de la faire.",
        "Lascia perdere il lavoro per {x}. Non serve più.",
    ),
    "move": (
        "Correction for {x}. The deadline is now {day}.",
        "Korrektur für {x}. Die neue Frist ist {day}.",
        "Rectificatif pour {x}. La nouvelle échéance est fixée à {day}.",
        "Correzione per {x}. La nuova scadenza è {day}.",
    ),
    "duplicate": (
        "I copied the line for {x} twice across the lists. Ignore the duplicate in this email and use the original request.",
        "Der Punkt für {x} steht auf beiden Listen. Ignoriere das Duplikat in dieser Mail und halte dich an die erste Anfrage.",
        "La ligne pour {x} figure sur les deux listes. Ignore le doublon dans ce mail et garde la demande initiale.",
        "La voce per {x} compare in entrambe le liste. Ignora il doppione in questa email e segui la prima richiesta.",
    ),
    "doubt": (
        "I'm checking whether we still need the work for {x}. I don't have an answer yet.",
        "Ich kläre gerade, ob wir den Punkt für {x} noch brauchen. Das ist noch offen.",
        "Je vérifie si on a encore besoin de ce travail pour {x}. Je n'ai pas encore la réponse.",
        "Sto verificando se serve ancora il lavoro per {x}. Non ho ancora una risposta.",
    ),
    "reopen": (
        "I was wrong about {x}. Please do that task after all, with the original deadline.",
        "Bei {x} lag ich falsch. Bitte erledige das doch zum ursprünglichen Termin.",
        "Je me suis trompé pour {x}. Fais finalement ce travail pour la date prévue au départ.",
        "Mi sbagliavo su {x}. Fai quel lavoro entro la scadenza iniziale.",
    ),
    "pending": (
        "I haven't finished the work for {x} yet.",
        "Mit {x} bin ich noch nicht fertig.",
        "Je n'ai pas encore fini pour {x}.",
        "Non ho ancora finito il lavoro per {x}.",
    ),
    "note": (
        "Actually, I only changed the spelling of {x} in the notes. The work stays the same.",
        "Eigentlich habe ich nur die Schreibweise von {x} in den Notizen korrigiert. Die Aufgabe bleibt gleich.",
        "En fait, j'ai juste corrigé l'orthographe de {x} dans les notes. Le travail reste le même.",
        "In realtà ho solo corretto come si scrive {x} negli appunti. Il lavoro resta lo stesso.",
    ),
}


def _pair(scene, locale, number, names, days):
    language = LANGUAGES[locale]
    family = f"history-{scene}"
    group = f"{family}-{language}-{number:03}"
    action, done, background = SCENES[scene][locale].split("|")
    copy = {key: versions[locale] for key, versions in COPY.items()}
    first, second, other = names
    deadline, revised = days
    mode = number % 10
    prior = mode < 4
    intro = copy["list" if prior else "todo"]
    text = intro if number % 3 else background + "\n\n" + intro
    lines = {}
    for name in (first, second):
        phrase = action.format(x=name) + copy["dates"].format(day=deadline)
        text += "\n"
        lines[name] = dict(start=len(text), end=len(text) + len(phrase), text=phrase)
        text += phrase + "."
    if number % 3 == 1:
        text += "\n\n" + background
    for x, y in ((first, second), (second, first)):
        def say(key, who):
            return copy[key].format(x=who, day=revised)

        history = [background] if number % 3 == 2 else [say("note", other)]
        later = []
        state = {x: "active", y: "active"}
        if prior:
            history.append(lines[first]["text"] + ". " + lines[second]["text"] + ".")
            if mode == 0:
                history.append(done.format(x=x))
                state[x] = "completed"
            elif mode == 1:
                history.extend([say("pending", y), say("cancel", x)])
                state[x] = "withdrawn"
            elif mode == 2:
                history.append(say("move", x))
                state[x] = "replaced"
            else:
                history.extend([say("cancel", first), say("cancel", second), say("reopen", x)])
                state[y] = "withdrawn"
        elif mode == 4:
            history.append(lines[x]["text"] + ".")
            later.append(say("duplicate", x))
            state[x] = "redundant"
        elif mode == 5:
            later.extend([done.format(x=x), say("pending", y)])
            state[x] = "completed"
        elif mode == 6:
            later.extend([say("cancel", x), say("note", y)])
            state[x] = "withdrawn"
        elif mode == 7:
            later.extend([done.format(x=other), say("move", x)])
            state[x] = "replaced"
        elif mode == 8:
            later.extend([say("doubt", x), say("pending", y)])
            state[x] = "uncertain"
        else:
            later.extend([say("cancel", first), say("cancel", second), say("reopen", x)])
            state[y] = "withdrawn"
        yield dict(
            family=family, group=group, language=language, text=text, history=history, later=later,
            candidates=[dict(line, status=state[name]) for name, line in lines.items()],
        )


def rows():
    """Keep every pair together and split by family across languages."""
    for scene in SCENES:
        if scene in {"garden", "repairs", "archive"}:
            pool = CODES
        elif scene in {"pets", "school", "theatre"}:
            pool = NAMES
        else:
            pool = TITLES
        for locale, calendar in enumerate(COPY["days"]):
            rng = Random(scene)
            weekdays = calendar.split()
            keys = [(x, y, d) for x in pool for y in pool if x != y for d in weekdays]
            for number, (first, second, deadline) in enumerate(rng.sample(keys, 500)):
                other = rng.choice([n for n in pool if n not in (first, second)])
                revised = rng.choice([d for d in weekdays if d != deadline])
                yield from _pair(scene, locale, number, (first, second, other), (deadline, revised))
