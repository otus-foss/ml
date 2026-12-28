"""Mirrored synthetic travel, delivery and reservation conversations.

Each reference pair stays together across all outcomes. Hold out entire
families when measuring generalization to new kinds of requests.
"""

LANGUAGES = ("en", "de", "fr", "it")

# The same instructions can be quoted again within the body. The first
# occurrence carries the information and the second is redundant.
SCENES = {
    "ferry": (
        "Board ferry {ref} at {time}.|Geh um {time} an Bord der Fähre {ref}.|Embarquez sur le ferry {ref} à {time}.|Imbarcati sul traghetto {ref} alle {time}.",
        "The last passenger has boarded {ref}.|Alle Fahrgäste sind an Bord von {ref}.|Tous les passagers sont à bord du {ref}.|Tutti i passeggeri sono a bordo del {ref}.",
        "The crossing on {ref} is off because of the wind.|Die Überfahrt mit {ref} fällt wegen Wind aus.|La traversée {ref} est annulée à cause du vent.|La corsa {ref} è annullata per il vento.",
        "Boarding for {ref} has moved to {new}.|Für {ref} beginnt der Einstieg jetzt um {new}.|L'embarquement du {ref} passe à {new}.|Il nuovo orario di imbarco per {ref} è {new}.",
        "The bike racks are on the lower deck.|Die Radständer sind auf dem unteren Deck.|Les vélos vont sur le pont inférieur.|Le rastrelliere sono sul ponte inferiore.",
    ),
    "workshop": (
        "Open the doors for workshop {ref} at {time}.|Öffne um {time} die Türen für Workshop {ref}.|Ouvrez les portes de l'atelier {ref} à {time}.|Apri le porte del laboratorio {ref} alle {time}.",
        "I've let everyone into {ref}.|Ich habe alle für {ref} reingelassen.|J'ai fait entrer tout le monde pour {ref}.|Ho già fatto entrare tutti per {ref}.",
        "We've dropped {ref} from the programme.|Wir haben {ref} aus dem Programm genommen.|Nous avons retiré {ref} du programme.|Abbiamo tolto {ref} dal programma.",
        "For {ref}, please open at {new} instead.|Mach für {ref} bitte stattdessen um {new} auf.|Pour {ref}, ouvrez plutôt à {new}.|Per {ref} apri invece alle {new}.",
        "We left the name tags at reception.|Die Namensschilder liegen am Empfang.|Les badges sont à l'accueil.|I cartellini sono alla reception.",
    ),
    "rental": (
        "Return the keys for car {ref} by {time}.|Gib den Schlüssel für Wagen {ref} bis {time} ab.|Rendez les clés de la voiture {ref} avant {time}.|Riconsegna le chiavi dell'auto {ref} entro le {time}.",
        "The desk has the keys to {ref} now.|Der Schalter hat den Schlüssel für {ref} bekommen.|Le comptoir a reçu les clés de {ref}.|Le chiavi di {ref} sono già al banco.",
        "Keep the keys to {ref} until further notice.|Behalt den Schlüssel für {ref} bis auf Weiteres.|Gardez les clés de {ref} jusqu'à nouvel ordre.|Tieni le chiavi di {ref} fino a nuovo avviso.",
        "The new key return deadline for {ref} is {new}.|Neue Frist für die Schlüsselrückgabe bei {ref} ist {new}.|Pour {ref}, la nouvelle heure limite de restitution des clés est {new}.|Per {ref} il nuovo termine per la consegna delle chiavi è alle {new}.",
        "The counter is just past the lifts.|Der Schalter ist gleich hinter den Aufzügen.|Le comptoir se trouve après les ascenseurs.|Il banco è subito dopo gli ascensori.",
    ),
    "freight": (
        "Weigh pallet {ref} at {time}.|Wiege Palette {ref} um {time}.|Pesez la palette {ref} à {time}.|Pesa il bancale {ref} alle {time}.",
        "We've recorded the weight of {ref}.|Das Gewicht von {ref} ist erfasst.|Le poids de {ref} est enregistré.|Abbiamo registrato il peso di {ref}.",
        "Skip the weighing for {ref}.|Lass das Wiegen bei {ref} aus.|Inutile de peser {ref}.|Non serve pesare {ref}.",
        "Use the {new} weighing slot for {ref} instead.|Nimm für {ref} stattdessen den Wiegetermin um {new}.|Pour {ref}, prenez plutôt le créneau de pesée de {new}.|Per {ref} usa invece il turno di pesatura delle {new}.",
        "The scale is next to the loading ramp.|Die Waage steht neben der Laderampe.|La balance est près du quai de chargement.|La bilancia è accanto alla rampa di carico.",
    ),
    "studio": (
        "Reserve studio {ref} for {time}.|Buche Studio {ref} für {time}.|Réservez le studio {ref} pour {time}.|Prenota lo studio {ref} per le {time}.",
        "I've booked {ref} myself.|Ich habe {ref} selbst gebucht.|J'ai réservé {ref} moi-même.|Ho prenotato io {ref}.",
        "We no longer need studio {ref}.|Studio {ref} brauchen wir nicht mehr.|Le studio {ref} ne nous sert plus.|Lo studio {ref} non ci serve più.",
        "Please book {ref} for {new} instead.|Buche {ref} bitte stattdessen für {new}.|Réservez plutôt {ref} pour {new}.|Prenota invece {ref} per le {new}.",
        "The recording team is bringing its own microphones.|Das Team bringt eigene Mikrofone mit.|L'équipe apporte ses propres micros.|La squadra porta i propri microfoni.",
    ),
    "catering": (
        "Serve lunch to group {ref} at {time}.|Serviere Gruppe {ref} um {time} das Mittagessen.|Servez le déjeuner au groupe {ref} à {time}.|Servi il pranzo al gruppo {ref} alle {time}.",
        "Everyone in {ref} has eaten.|Alle aus {ref} haben gegessen.|Tout le groupe {ref} a mangé.|Tutto il gruppo {ref} ha pranzato.",
        "Group {ref} won't stay for lunch.|Gruppe {ref} bleibt nicht zum Mittagessen.|Le groupe {ref} ne reste pas déjeuner.|Il gruppo {ref} non si ferma a pranzo.",
        "Group {ref} will eat at {new} instead.|Gruppe {ref} isst stattdessen um {new}.|Le groupe {ref} déjeunera plutôt à {new}.|Il gruppo {ref} pranzerà invece alle {new}.",
        "The room has two serving counters.|Der Saal hat zwei Essensausgaben.|La salle dispose de deux buffets.|In sala ci sono due banconi.",
    ),
    "hotel": (
        "Bring the cot to room {ref} at {time}.|Bring das Kinderbett um {time} in Zimmer {ref}.|Apportez le lit bébé dans la chambre {ref} à {time}.|Porta la culla in camera {ref} alle {time}.",
        "The cot is already in {ref}.|Das Kinderbett steht schon in {ref}.|Le lit bébé est déjà dans la chambre {ref}.|La culla è già in camera {ref}.",
        "The guests in {ref} declined the cot.|Die Gäste in {ref} möchten kein Kinderbett.|Les occupants de {ref} ont refusé le lit bébé.|Gli ospiti di {ref} hanno rinunciato alla culla.",
        "For {ref}, deliver the cot at {new} instead.|Für {ref} bring das Bett bitte stattdessen um {new}.|Pour {ref}, apportez le lit plutôt à {new}.|Per {ref} porta invece la culla alle {new}.",
        "Fresh sheets are in the cupboard.|Frische Laken liegen im Schrank.|Les draps propres sont dans l'armoire.|Le lenzuola pulite sono nell'armadio.",
    ),
    "rail": (
        "Meet train {ref} at {time}.|Sei um {time} zur Ankunft von Zug {ref} da.|Accueillez le train {ref} à {time}.|Attendi il treno {ref} alle {time}.",
        "I met {ref} on the platform myself.|Ich habe {ref} selbst am Gleis abgepasst.|J'ai accueilli le train {ref} sur le quai.|Ho accolto io il treno {ref} sul binario.",
        "Train {ref} will bypass this station.|Zug {ref} hält hier heute nicht.|Le train {ref} ne s'arrêtera pas ici.|Il treno {ref} salterà questa fermata.",
        "Meet {ref} at {new} rather than {time}.|Sei für {ref} um {new} statt um {time} da.|Accueillez {ref} à {new} au lieu de {time}.|Attendi {ref} alle {new} invece che alle {time}.",
        "The footbridge is open again.|Der Steg ist wieder offen.|La passerelle est de nouveau ouverte.|La passerella è di nuovo aperta.",
    ),
    "delivery": (
        "Collect parcel {ref} by {time}.|Hol Paket {ref} bis {time} ab.|Retirez le colis {ref} avant {time}.|Ritira il pacco {ref} entro le {time}.",
        "I picked up {ref} on my way home.|Ich habe {ref} auf dem Heimweg abgeholt.|J'ai récupéré {ref} en rentrant.|Ho ritirato {ref} tornando a casa.",
        "Don't collect {ref}. It's going back to the sender.|Hol {ref} nicht ab. Es geht zurück an den Absender.|Ne retirez pas {ref}. Le colis repart chez l'expéditeur.|Non ritirare {ref}. Torna al mittente.",
        "The new collection deadline for {ref} is {new}.|Die neue Abholfrist für {ref} endet um {new}.|Pour {ref}, la nouvelle heure limite de retrait est {new}.|Per {ref} il nuovo termine di ritiro è alle {new}.",
        "The depot is behind the petrol station.|Das Depot liegt hinter der Tankstelle.|Le dépôt est derrière la station-service.|Il deposito è dietro il distributore.",
    ),
    "tour": (
        "Start tour {ref} at {time}.|Starte Führung {ref} um {time}.|Commencez la visite {ref} à {time}.|Inizia la visita {ref} alle {time}.",
        "Our guide has already started {ref}.|Unser Guide hat {ref} schon gestartet.|Notre guide a déjà commencé la visite {ref}.|La guida ha già iniziato la visita {ref}.",
        "We cancelled tour {ref} after the storm.|Nach dem Sturm haben wir Führung {ref} abgesagt.|Nous avons annulé la visite {ref} après l'orage.|Dopo il temporale abbiamo annullato la visita {ref}.",
        "The new start time for {ref} is {new}.|Die neue Startzeit für {ref} ist {new}.|Le nouveau départ de la visite {ref} est à {new}.|Il nuovo orario di inizio per {ref} è alle {new}.",
        "The guide has a spare radio.|Die Reiseleitung hat ein Ersatzfunkgerät.|Le guide a une radio de secours.|La guida ha una radio di scorta.",
    ),
}

DOUBT = (
    "I can't confirm whether the instructions for {ref} still apply.|Ich weiß nicht, ob die Anweisung für {ref} noch gilt.|Je ne sais pas si la consigne pour {ref} tient toujours.|Non so se l'indicazione per {ref} sia ancora valida.",
    "Two versions conflict for {ref}. We're checking which one to use.|Für {ref} gibt es zwei widersprüchliche Fassungen. Wir prüfen, welche gilt.|Deux versions se contredisent pour {ref}. Nous vérifions laquelle suivre.|Le due versioni per {ref} si contraddicono. Stiamo verificando quale seguire.",
)
UNCHANGED = (
    "Actually, nothing has changed for {ref}.|Für {ref} ändert sich übrigens nichts.|En fait, rien ne change pour {ref}.|In realtà non cambia nulla per {ref}.",
    "The cancellation notice was a mistake. The original plan for {ref} stands.|Die Absage war ein Fehler. Für {ref} bleibt alles wie geplant.|L'avis d'annulation était une erreur. Pour {ref}, le programme initial reste valable.|L'avviso di annullamento era un errore. Per {ref} vale il piano iniziale.",
)
QUESTION = (
    "Could you send me the plan for today?|Schickst du mir den Plan für heute?|Pouvez-vous m'envoyer le programme du jour ?|Mi mandi il programma di oggi?",
    "What do you need me to do this afternoon?|Was soll ich heute Nachmittag erledigen?|Que dois-je faire cet après-midi ?|Cosa devo fare oggi pomeriggio?",
)
INTRO = (
    "Here's today's list.|Hier ist die Liste für heute.|Voici la liste du jour.|Ecco la lista di oggi.",
    "Thanks for covering my shift.|Danke fürs Einspringen.|Merci de me remplacer.|Grazie per aver preso il mio turno.",
    "I've checked the schedule.|Ich habe den Zeitplan geprüft.|J'ai vérifié le planning.|Ho controllato gli orari.",
)
UPDATE = "One more thing.|Noch etwas.|Une dernière chose.|Ancora una cosa."


def _clock(minutes):
    return f"{minutes // 60:02}:{minutes % 60:02}"


def _example(family, language, group, parts, history, later):
    text = ""
    candidates = []
    for separator, sentence, status in parts:
        text += separator
        if status:
            phrase = sentence.removesuffix(".")
            candidates.append(dict(start=len(text), end=len(text) + len(phrase), text=phrase, status=status))
        text += sentence
    return dict(family=family, group=group, language=language, text=text,
                history=history, later=later, candidates=candidates)


def _variants(name, scene, lang, index, number):
    def local(line):
        return line.split("|")[index]

    request, completed, withdrawn, replaced, aside = map(local, scene)
    family = "events-" + name
    group = f"{family}-{lang}-{number:02}"
    ref = 1000 + list(SCENES).index(name) * 700 + number * 5
    minute = (720 if name == "catering" else 780) + number % 12 * 5
    slots = [
        dict(ref=ref + i, time=_clock(minute + 30 * i), new=_clock(minute + 30 * i + (15 if number % 3 else -10)))
        for i in range(3)
    ]
    if number % 2:
        slots[0], slots[1] = slots[1], slots[0]
    instructions = [request.format(**s) for s in slots[:2]]
    history = [local(QUESTION[number % 2])] if number % 4 else []
    intro = local(INTRO[number % len(INTRO)])
    separator = (" ", "\n", "\n\n")[number % 3]
    # Each variant changes only which reference the follow-up addresses.
    for k, (status, template) in enumerate((
        ("completed", completed),
        ("withdrawn", withdrawn),
        ("replaced", replaced),
        ("uncertain", local(DOUBT[number % 2])),
        ("active", local(UNCHANGED[number % 2])),
    )):
        for side in (0, 1):
            target = slots[side]
            labels = ["active", "active"]
            labels[side] = status
            update = template.format(**target)
            later = []
            parts = [("", intro, None)]
            if number % 3 == 0:
                parts.append(("\n", aside, None))
            # A near-identical third reference must leave the pair untouched.
            if status == "active" and number % 4 == 0:
                update = withdrawn.format(**slots[2]) + " " + update
            if status == "active" and number % 4 == 1:
                update = instructions[side]
            if status == "withdrawn" and number % 5 == 0:
                update += " " + completed.format(**slots[1 - side])
                labels[1 - side] = "completed"
            for j, line in enumerate(instructions):
                parts.append((separator, line, labels[j]))
            if number % 3 == 1:
                parts.append(("\n", aside, None))
            duplicate = status == "active" and number % 4 == 1
            if duplicate or (number + k) % 3 == 0:
                parts.append(("\n\n", local(UPDATE), None))
                mark = "redundant" if duplicate else "active" if status == "replaced" else None
                parts.append((" ", update, mark))
            else:
                later.append(update)
                if number % 3 == 2:
                    later.insert((number // 3) % 2, aside)
            yield _example(family, lang, group, parts, list(history), later)


def rows():
    for name, scene in SCENES.items():
        for index, lang in enumerate(LANGUAGES):
            for number in range(100):
                yield from _variants(name, scene, lang, index, number)
