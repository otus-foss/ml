"""Synthetic conversations where a reply resolves one of two requests.

Keep each group together. Hold out entire families to keep translations and
variations of a request on one side of an evaluation split.
"""

LANGUAGES = ("en", "de", "fr", "it")
NAMES = ("Jo", "Alex", "Simone", "Kim", "Nico", "Toni", "Sam", "Lou", "Robin", "Noor")

# Each entry has a subject, a request and a reply from the person who acted.
# The subject fits a localized lead-in for replies from either side.
SCENES = {
    "residency": (
        ("the passport", "Upload your passport by {}", "I've uploaded my passport."),
        ("the address check", "Send proof of residence by {}", "I've sent the proof of residence."),
        ("dem Pass", "Lade deinen Pass bis {} hoch", "Mein Pass ist hochgeladen."),
        ("dem Wohnsitznachweis", "Schick uns bis {} den Wohnsitznachweis", "Ich habe den Wohnsitznachweis geschickt."),
        ("le passeport", "Dépose ton passeport en ligne avant {}", "J'ai déposé mon passeport en ligne."),
        ("le domicile", "Envoie un justificatif de domicile avant {}", "Je viens d'envoyer le justificatif de domicile."),
        ("il passaporto", "Carica il passaporto entro {}", "Ho caricato il passaporto."),
        ("la residenza", "Invia il certificato di residenza entro {}", "Ho inviato il certificato di residenza."),
    ),
    "studio": (
        ("the microphones", "Test the microphones by {}", "I tested the mics this morning."),
        ("the rehearsal", "Book the rehearsal room by {}", "The rehearsal room is booked."),
        ("den Mikrofonen", "Teste bis {} die Mikrofone", "Die Mikros habe ich schon getestet."),
        ("der Probe", "Reserviere bis {} den Proberaum", "Den Proberaum habe ich reserviert."),
        ("les micros", "Teste les micros avant {}", "J'ai testé les micros ce matin."),
        ("la répétition", "Réserve la salle de répétition avant {}", "La salle de répétition est réservée."),
        ("i microfoni", "Prova i microfoni entro {}", "Ho già provato i microfoni."),
        ("le prove", "Prenota la sala prove entro {}", "Ho prenotato la sala prove."),
    ),
    "lease": (
        ("the deposit", "Transfer the deposit by {}", "I paid the deposit yesterday."),
        ("the lease", "Sign the lease by {}", "I've signed the lease."),
        ("der Kaution", "Überweise die Kaution bis {}", "Die Kaution habe ich gestern überwiesen."),
        ("dem Mietvertrag", "Unterschreibe den Mietvertrag bis {}", "Der Mietvertrag ist unterschrieben."),
        ("la caution", "Verse la caution avant {}", "J'ai versé la caution hier."),
        ("le bail", "Signe le bail avant {}", "J'ai signé le bail."),
        ("il deposito", "Versa il deposito entro {}", "Ho versato il deposito ieri."),
        ("il contratto", "Firma il contratto di affitto entro {}", "Ho firmato il contratto di affitto."),
    ),
    "school-trip": (
        ("the trip", "Return the trip consent form by {}", "I handed in the permission slip."),
        ("the meal", "Choose a packed lunch by {}", "I selected the vegetarian lunch."),
        ("dem Ausflug", "Gib die Einverständniserklärung für den Ausflug bis {} ab", "Ich habe die Einverständniserklärung abgegeben."),
        ("dem Essen", "Wähle bis {} ein Lunchpaket aus", "Das vegetarische Lunchpaket habe ich ausgewählt."),
        ("la sortie", "Rends l'autorisation de sortie avant {}", "J'ai rendu l'autorisation signée."),
        ("le repas", "Choisis ton panier-repas avant {}", "J'ai choisi le repas végétarien."),
        ("la gita", "Consegna il permesso per la gita entro {}", "Ho consegnato il permesso firmato."),
        ("il pranzo", "Scegli il pranzo al sacco entro {}", "Ho scelto il pranzo vegetariano."),
    ),
    "print": (
        ("the cover", "Approve the cover proof by {}", "I've approved the cover."),
        ("the spine", "Check the spine width by {}", "I checked the spine width against the sample."),
        ("dem Umschlag", "Gib den Umschlag bis {} frei", "Den Umschlag habe ich freigegeben."),
        ("dem Buchrücken", "Prüfe die Breite des Buchrückens bis {}", "Die Breite des Buchrückens habe ich geprüft."),
        ("la couverture", "Valide la couverture avant {}", "J'ai validé la couverture."),
        ("le dos du livre", "Vérifie la largeur du dos avant {}", "J'ai vérifié la largeur du dos."),
        ("la copertina", "Approva la copertina entro {}", "Ho approvato la copertina."),
        ("il dorso", "Verifica la larghezza del dorso entro {}", "Ho controllato la larghezza del dorso."),
    ),
    "volunteers": (
        ("the route", "Mark the route by {}", "I put up all the route markers."),
        ("the drinks", "Collect the water bottles by {}", "I picked up all the water bottles."),
        ("der Strecke", "Markiere bis {} die Strecke", "Ich habe die ganze Strecke markiert."),
        ("den Getränken", "Hol bis {} die Wasserflaschen ab", "Die Wasserflaschen habe ich abgeholt."),
        ("le parcours", "Balise le parcours avant {}", "J'ai fini de baliser le parcours."),
        ("les boissons", "Récupère les bouteilles d'eau avant {}", "J'ai récupéré toutes les bouteilles d'eau."),
        ("il percorso", "Segna il percorso entro {}", "Ho segnato tutto il percorso."),
        ("le bevande", "Ritira le bottiglie d'acqua entro {}", "Ho ritirato tutte le bottiglie d'acqua."),
    ),
    "gallery": (
        ("the sculpture", "Pack the sculpture by {}", "I packed the sculpture in its crate."),
        ("the labels", "Print the exhibition labels by {}", "I've printed all the labels."),
        ("der Skulptur", "Verpacke die Skulptur bis {}", "Die Skulptur ist verpackt."),
        ("den Schildern", "Drucke bis {} die Schilder für die Ausstellung", "Ich habe alle Schilder gedruckt."),
        ("la sculpture", "Emballe la sculpture avant {}", "La sculpture est dans sa caisse."),
        ("les cartels", "Imprime les cartels avant {}", "J'ai imprimé tous les cartels."),
        ("la scultura", "Imballa la scultura entro {}", "Ho imballato la scultura."),
        ("le didascalie", "Stampa le didascalie entro {}", "Ho stampato tutte le didascalie."),
    ),
    "bike": (
        ("the chain", "Replace the chain by {}", "I fitted a new chain."),
        ("the brakes", "Adjust the brakes by {}", "I've adjusted both brakes."),
        ("der Kette", "Wechsle die Kette bis {}", "Die neue Kette ist montiert."),
        ("den Bremsen", "Stell die Bremsen bis {} ein", "Ich habe beide Bremsen eingestellt."),
        ("la chaîne", "Change la chaîne avant {}", "J'ai monté la nouvelle chaîne."),
        ("les freins", "Règle les freins avant {}", "J'ai réglé les deux freins."),
        ("la catena", "Cambia la catena entro {}", "Ho montato la catena nuova."),
        ("i freni", "Regola i freni entro {}", "Ho regolato entrambi i freni."),
    ),
    "conference": (
        ("the talk", "Submit the talk title by {}", "I submitted the title of my talk."),
        ("the badge", "Confirm the name on your badge by {}", "I confirmed the name on my badge."),
        ("dem Vortrag", "Reiche bis {} den Titel deines Vortrags ein", "Ich habe den Vortragstitel eingereicht."),
        ("dem Namensschild", "Bestätige bis {} den Namen für dein Namensschild", "Ich habe den Namen für das Schild bestätigt."),
        ("la conférence", "Envoie le titre de ta conférence avant {}", "J'ai envoyé le titre de ma conférence."),
        ("le badge", "Confirme le nom à inscrire sur ton badge avant {}", "J'ai confirmé le nom pour mon badge."),
        ("la relazione", "Invia il titolo della relazione entro {}", "Ho inviato il titolo della relazione."),
        ("il badge", "Conferma il nome da stampare sul badge entro {}", "Ho confermato il nome per il badge."),
    ),
    "garden": (
        ("the beds", "Weed the raised beds by {}", "I cleared the weeds from all the beds."),
        ("the tools", "Return the borrowed tools by {}", "I returned the borrowed tools."),
        ("den Beeten", "Jäte die Hochbeete bis {}", "Ich habe alle Hochbeete gejätet."),
        ("dem Werkzeug", "Gib das geliehene Werkzeug bis {} zurück", "Ich habe das Werkzeug zurückgegeben."),
        ("les bacs", "Désherbe les bacs avant {}", "J'ai désherbé tous les bacs."),
        ("les outils", "Rapporte les outils empruntés avant {}", "J'ai rapporté les outils."),
        ("le aiuole", "Togli le erbacce dalle aiuole entro {}", "Ho tolto tutte le erbacce dalle aiuole."),
        ("gli attrezzi", "Restituisci gli attrezzi entro {}", "Ho restituito tutti gli attrezzi."),
    ),
}

# Four ways of referring to a task include its subject, its position and an
# exact repetition. The positional replies change meaning when order flips.
DAYS = (
    ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"),
    ("Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag"),
    ("lundi", "mardi", "mercredi", "jeudi", "vendredi"),
    ("lunedì", "martedì", "mercoledì", "giovedì", "venerdì"),
)
OPENINGS = (
    ("Hi {}, thanks for getting back to me.", "Thanks for taking this on, {}.", "{}, here are the two things we discussed.", "Hi {}! I checked with the team this morning."),
    ("Hallo {}, danke für deine Rückmeldung.", "Danke für deine Hilfe, {}.", "{}, hier sind die beiden besprochenen Punkte.", "Hallo {}! Ich habe heute früh mit dem Team gesprochen."),
    ("Bonjour {}, merci pour ta réponse.", "Merci pour ton aide, {}.", "{}, voici les deux points dont on a parlé.", "Salut {} ! J'ai vu l'équipe ce matin."),
    ("Ciao {}, grazie per la risposta.", "Grazie per il tuo aiuto, {}.", "{}, ecco i due punti di cui abbiamo parlato.", "Ciao {}! Stamattina ho parlato con il gruppo."),
)
HISTORY = (
    ("Which items are still open?", "I have time this week. What do you need?", "The old list had three items. Does that still apply?"),
    ("Was ist noch offen?", "Ich habe diese Woche Zeit. Was brauchst du?", "Auf der alten Liste standen drei Punkte. Gilt das noch?"),
    ("Que reste-t-il à faire ?", "J'ai du temps cette semaine. De quoi as-tu besoin ?", "Il y avait trois points sur la liste. C'est toujours le cas ?"),
    ("Cosa resta da fare?", "Questa settimana ho tempo. Cosa ti serve?", "Prima c'erano tre voci sulla lista. È ancora così?"),
)
TOPICS = (
    ("About {}, ", "On the first item, ", "On the second item, "),
    ("Zu {} gibt es Neuigkeiten. ", "Zum ersten Punkt. ", "Zum zweiten Punkt. "),
    ("Pour {}, ", "Pour le premier point, ", "Pour le deuxième point, "),
    ("Per quanto riguarda {}, ", "Per il primo punto, ", "Per il secondo punto, "),
)
REPLIES = {
    "completed": (
        ("I've just finished it.", "that's done now."),
        ("Das habe ich gerade erledigt.", "Damit bin ich fertig."),
        ("je viens de terminer.", "c'est fait."),
        ("ho appena finito.", "ho già fatto tutto."),
    ),
    "withdrawn": (
        ("we no longer need this.", "please drop that request."),
        ("Das brauchen wir nicht mehr.", "Bitte streich das von der Liste."),
        ("on n'en a plus besoin.", "tu peux oublier ma demande."),
        ("non serve più.", "ritiro la richiesta."),
    ),
    "replaced": (
        ("the new deadline is {}.", "the deadline has moved to {}."),
        ("Der neue Termin ist {}.", "Die Frist verschiebt sich auf {}."),
        ("la nouvelle échéance est fixée à {}.", "le délai passe à {}."),
        ("la nuova scadenza è {}.", "la scadenza passa a {}."),
    ),
    "uncertain": (
        ("I'm checking whether this is still needed.", "I may have to cancel this. I'll check."),
        ("Ich kläre noch, ob das nötig ist.", "Vielleicht entfällt das. Ich frage nach."),
        ("je vérifie si c'est encore nécessaire.", "il faudra peut-être annuler. Je me renseigne."),
        ("sto verificando se serve ancora.", "forse dovrò annullare. Ti faccio sapere."),
    ),
}
REPEAT = (
    "A reminder with the same deadline.", "Zur Erinnerung, der Termin bleibt gleich.",
    "Petit rappel, la date reste la même.", "Un promemoria, la scadenza resta la stessa.",
)
STILL_OPEN = (
    ("Actually, I cancelled our call. Both requests still stand.", "I've read both. I haven't done either yet."),
    ("Ich habe nur unser Telefonat abgesagt. Beide Aufgaben bleiben.", "Ich habe beides gelesen, aber noch nichts erledigt."),
    ("En fait, j'ai annulé notre appel. Les deux demandes tiennent toujours.", "J'ai tout lu mais je n'ai encore rien fait."),
    ("In realtà ho annullato la telefonata. Entrambe le richieste restano valide.", "Ho letto tutto ma non ho ancora fatto nulla."),
)
ACK = (
    "Thanks, I've seen the list.", "Danke, ich habe die Liste gesehen.",
    "Merci, j'ai bien reçu la liste.", "Grazie, ho visto la lista.",
)


def _update(lang, status, task, position, variant, new_day):
    subject, request, done = task
    if status == "redundant":
        return f"{REPEAT[lang]} {request}."
    if status == "completed" and variant % 3 != 0:
        return done
    topic = TOPICS[lang][position + 1 if variant % 3 == 0 else 0]
    return topic.format(subject) + REPLIES[status][lang][variant % 2].format(new_day)


def _group(scene, tasks, lang, index):
    days = DAYS[lang]
    name, first = divmod(index, 10)
    day, order = divmod(first, 2)
    items = tasks[::-1] if order else tasks
    # Vary the second due date independently from the order and the first date.
    dates = (day, (day + name) % len(days))
    actions = [(s, q.format(days[d]), a) for (s, q, a), d in zip(items, dates, strict=True)]
    opening = OPENINGS[lang][(name + day) % 4].format(NAMES[name])
    separator = (" ", "\n", "\n\n")[(name + 2 * day) % 3]
    text = opening + "\n\n" + separator.join(q + "." for _, q, _ in actions)
    history = [HISTORY[lang][name % 3]] if (day + name) % 4 else []
    family = f"requests-{scene}"
    group = f"{family}-{LANGUAGES[lang]}-{index:03d}"

    def example(statuses, updates):
        candidates = []
        for (_, phrase, _), status in zip(actions, statuses, strict=True):
            start = text.index(phrase)
            candidates.append(dict(start=start, end=start + len(phrase), text=phrase, status=status))
        return dict(family=family, group=group, language=LANGUAGES[lang], text=text,
                    history=history.copy(), later=updates, candidates=candidates)

    # Rotate the omitted state so each of the five transitions gets equal coverage.
    states = (*REPLIES, "redundant")
    for number, status in enumerate(states):
        if number == (day + name) % len(states):
            continue
        for pos in (0, 1):
            new_day = days[(dates[pos] + 1 + name % 4) % len(days)]
            update = _update(lang, status, actions[pos], pos, index + number, new_day)
            updates = [ACK[lang], update] if (index + number) % 4 == 1 else [update]
            labels = ["active", "active"]
            labels[pos] = status
            yield example(labels, updates)

    yield example(["active", "active"], [STILL_OPEN[lang][(day + name) % 2]])
    yield example(["completed", "completed"], [actions[1][2], actions[0][2]])


def rows():
    for scene, translations in SCENES.items():
        for lang in range(len(LANGUAGES)):
            tasks = translations[2 * lang : 2 * lang + 2]
            for index in range(100):
                yield from _group(scene, tasks, lang, index)
