"""Paired examples for aggregate evaluation only. Keep out of training and tuning."""


def _pair(language, scene, status, mail, first, second, *, history=(), later=()):
    prefix, left, middle, right, suffix = mail.split("|")
    text = prefix + left + middle + right + suffix
    spans = ((len(prefix), left), (len(prefix + left + middle), right))
    for obsolete, update in enumerate((first, second)):
        before, after = list(history), list(later)
        # A redundant request was already satisfied when the sender wrote it.
        (before if status == "redundant" else after).append(update)
        yield {
            "family": f"diagnostic-{scene}",
            "group": f"diagnostic-{language}-{scene}",
            "language": language,
            "text": text,
            "history": before,
            "later": after,
            "candidates": [
                {
                    "start": start,
                    "end": start + len(phrase),
                    "text": phrase,
                    "status": status if index == obsolete else "active",
                }
                for index, (start, phrase) in enumerate(spans)
            ],
        }


def rows():
    yield from _pair(
        "en", "ferry", "completed",
        "We're taking two vans across. |Book a ferry spot for the blue van|. "
        "|Reserve a spot for the white van too|.",
        "The blue one's on the manifest. I haven't booked the white one yet.",
        "The white one's on the manifest. I haven't booked the blue one yet.",
        later=("I've booked both vans for the return trip. Still working on the outbound leg.",),
        history=("This thread is for outbound travel on Friday.",),
    )
    yield from _pair(
        "en", "studio", "withdrawn",
        "For the interview, |bring the spare mic|. |Pack the small tripod|. Thanks!",
        "The guest has a lapel mic. Leave the spare at home.",
        "We'll shoot handheld. Don't bother with the tripod.",
    )
    yield from _pair(
        "en", "archive", "redundant",
        "Hi Lee,\n|Scan the front of the deed|. |Scan the back as well|. "
        "The stamp should be legible.",
        "I've scanned the face of the deed. The reverse still needs doing.",
        "I've scanned the reverse of the deed. The front still needs doing.",
        later=("I've finished scanning both sides of the lease.",),
    )
    yield from _pair(
        "en", "roster", "replaced",
        "|Put June on the early shift|. |Assign Omar to the late shift|. "
        "I'll cover lunch.",
        "Change of plan. Vic gets June's early shift instead.",
        "Correction, Vic gets the late shift in place of Omar.",
        history=("Saturday's rota is final. We're sorting out Sunday now.",),
    )
    yield from _pair(
        "en", "keys", "completed",
        "Before you go, |drop the brass key at reception|. "
        "|Take the silver key to the caretaker|.",
        "Reception signed for the brass one. The silver one's still in my pocket.",
        "The caretaker has the silver one. The brass one's still in my pocket.",
        later=("I returned the garage remote to the caretaker this morning.",),
    )
    yield from _pair(
        "en", "pastry", "redundant",
        "Last call for the bake sale! |Label the walnut brownies|. "
        "|Mark the lemon cakes as gluten free|.",
        "All the walnut brownies have their labels on already.",
        "The lemon cakes all have gluten free stickers on them already.",
        history=("I labelled the almond biscuits yesterday.",),
    )
    yield from _pair(
        "en", "reading", "withdrawn",
        "Two stops left on the tour. |Get a head count for Bath|. "
        "|Find out how many are coming to York|.",
        "York is still on. Bath fell through, so skip that count.",
        "Bath is still on. York fell through, so skip that count.",
        later=("We've got the numbers for Bristol.",),
    )
    yield from _pair(
        "en", "proofs", "replaced",
        "Hi Pat, |send the cover proof to Drew|. |Send the index proof to Alex|. "
        "Both files are in the folder.",
        "I gave you the wrong address for the cover. Send it to Jo instead of Drew.",
        "The index should go to Jo instead of Alex. My mistake.",
        later=("Drew and Alex have both received the chapter proofs.",),
    )

    yield from _pair(
        "de", "keller", "redundant",
        "Hoi Ben\n|Lies bitte den Stromzähler im Keller ab|. "
        "|Schreib auch den Stand der Wasseruhr auf|.",
        "Den Stromzähler im Keller habe ich schon abgelesen.",
        "Den Stand der Wasseruhr habe ich gestern schon aufgeschrieben.",
        later=("Im Dachgeschoss habe ich jetzt beide Zähler abgelesen.",),
    )
    yield from _pair(
        "de", "chor", "completed",
        "Für die Probe am Mittwoch fehlen uns noch zwei Zusagen. "
        "|Ruf bitte Eva an|. |Frag auch bei Nils telefonisch nach|.",
        "Nils ging nicht ran. Eva habe ich erreicht, sie kommt.",
        "Eva ging nicht ran. Nils habe ich erreicht, er kommt.",
        history=("Fürs Konzert haben beide schon zugesagt.",),
    )
    yield from _pair(
        "de", "werkstatt", "replaced",
        "|Bestell für die Werkstatt sechs Hocker|. "
        "|Besorg für den Kursraum vier Klapptische|. Danke dir!",
        "Für die Werkstatt nehmen wir statt der Hocker zwei Bänke.",
        "Für den Kursraum brauchen wir statt der Klapptische drei Stehpulte.",
    )
    yield from _pair(
        "de", "garten", "withdrawn",
        "Ich bin bis Sonntag weg. |Giess bitte die Tomaten am Fenster|. "
        "|Gib auch dem Basilikum auf dem Balkon Wasser|.",
        "Die Tomaten musst du doch nicht giessen. Ich nehme sie mit.",
        "Das Basilikum nehme ich mit. Darum musst du dich nicht kümmern.",
        later=("Die Pflanzen im Hof habe ich noch gegossen.",),
    )
    yield from _pair(
        "de", "verein", "completed",
        "Hallo Kim,\n|Überweise den Beitrag für Mai|. |Zahl bitte auch den Beitrag für Juni|. "
        "Die Kontonummer ist gleich geblieben.",
        "Die Überweisung für Mai ist raus. Für Juni habe ich noch nichts überwiesen.",
        "Die Überweisung für Juni ist raus. Für Mai habe ich noch nichts überwiesen.",
        later=("April ist bezahlt. Der Beleg liegt im Ordner.",),
    )
    yield from _pair(
        "de", "buehne", "withdrawn",
        "Noch kurz zum Aufbau. |Häng den Vorhang links auf|. "
        "|Stell rechts den Spiegel hin|.",
        "Links lassen wir die Wand frei. Der Vorhang fällt weg.",
        "Rechts bleibt der Durchgang offen. Lass den Spiegel im Lager.",
        history=("Im kleinen Saal stehen die Spiegel schon. Es geht um die grosse Bühne.",),
    )
    yield from _pair(
        "de", "fundbuero", "redundant",
        "Noch was zu den Fundsachen vom Wochenende. |Bring den roten Helm ins Fundbüro|. "
        "|Gib dort auch den schwarzen Rucksack ab|.",
        "Den roten Helm habe ich am Samstag im Fundbüro abgegeben.",
        "Den schwarzen Rucksack habe ich am Samstag ins Fundbüro gebracht.",
        history=("Der schwarze Helm und der rote Rucksack sind schon im Fundbüro.",),
    )
    yield from _pair(
        "de", "fahrplan", "replaced",
        "|Hol uns um acht am Bahnhof ab|. |Bring uns um 17 Uhr zum Hafen|. "
        "Wir haben nur Handgepäck.",
        "Unser Zug kommt später. Hol uns erst um neun statt um acht ab.",
        "Das Schiff legt früher ab. Fahr uns schon um 16 statt um 17 Uhr zum Hafen.",
        later=("Die Fahrt vom Hotel zum Flughafen am Sonntag ist gebucht.",),
    )

    yield from _pair(
        "fr", "cuisine", "withdrawn",
        "Bonjour Camille,\n|Prépare une soupe pour samedi|. "
        "|Fais une tarte pour dimanche|. On sera six.",
        "Samedi on mange dehors, laisse tomber la soupe.",
        "On saute le dessert dimanche, inutile de faire la tarte.",
        later=("J'ai fait la soupe et la tarte pour vendredi.",),
    )
    yield from _pair(
        "fr", "presse", "replaced",
        "Pour le prochain numéro, |mets le portrait en page quatre|. "
        "|Place le graphique en page huit|.",
        "Le portrait passe de la page quatre à la page six.",
        "Le graphique ira en page six au lieu de la page huit.",
        history=("Le numéro de mars est parti chez l'imprimeur. Passons à celui d'avril.",),
    )
    yield from _pair(
        "fr", "velo", "completed",
        "Mon vélo est au fond de la cour. |Gonfle le pneu avant|. "
        "|Remets de l'air dans le pneu arrière aussi|.",
        "Le pneu avant est gonflé. Je n'ai pas encore touché à l'arrière.",
        "Le pneu arrière est gonflé. Je n'ai pas encore touché à l'avant.",
        later=("J'ai gonflé les deux pneus du vélo de Léa.",),
    )
    yield from _pair(
        "fr", "expo", "redundant",
        "Salut,\n|Imprime les cartels des sculptures|. "
        "|Sors aussi les cartels des photos sur papier|. Le papier est dans le tiroir.",
        "Les cartels des sculptures sont déjà imprimés, je les ai sous les yeux.",
        "J'ai déjà imprimé les cartels des photos, ils sont sur mon bureau.",
        history=("Les tirages des photos sont prêts. Il reste les cartels.",),
    )
    yield from _pair(
        "fr", "relais", "completed",
        "|Inscris Zoé au relais du matin|. |Inscris Noé à celui du soir|. "
        "Les places partent vite.",
        "Zoé figure sur la liste du matin. Pour Noé, je n'ai pas validé le formulaire.",
        "Noé figure sur la liste du soir. Pour Zoé, je n'ai pas validé le formulaire.",
        later=("Zoé et Noé sont inscrits à la course individuelle.",),
    )
    yield from _pair(
        "fr", "colis", "replaced",
        "Pour la tournée de demain, |livrez les roses au théâtre|. "
        "|Déposez les lys à la mairie|.",
        "Le client a changé d'avis. Les roses vont au musée à la place du théâtre.",
        "Nouvelle adresse pour les lys. Apportez-les au musée et non à la mairie.",
        later=("La mairie et le théâtre ont reçu les bouquets de ce matin.",),
    )
    yield from _pair(
        "fr", "ecole", "redundant",
        "Il nous manque deux pièces pour le dossier. |Joignez la copie du livret de famille|. "
        "|Ajoutez une photo récente|.",
        "J'ai vérifié le dossier, la copie du livret de famille y est déjà.",
        "Une photo prise hier figure déjà dans le dossier.",
        later=("J'ai joint le justificatif de domicile.",),
    )
    yield from _pair(
        "fr", "cinema", "withdrawn",
        "Pour la séance de ce soir, |ouvre la billetterie à dix-huit heures|. "
        "|Installe les chaises dans le hall|.",
        "L'entrée sera libre. Pas besoin d'ouvrir la billetterie.",
        "On ne pourra pas s'asseoir dans le hall. Oublie les chaises.",
        history=("La séance de midi est terminée. Tout est rangé.",),
    )

    yield from _pair(
        "it", "treno", "replaced",
        "Ciao Ada, |prendi il treno delle sette per Pisa|. "
        "|Prenota il ritorno per le sedici|. Ci vediamo in stazione.",
        "Per l'andata prendi quello delle otto al posto di quello delle sette.",
        "Per il ritorno prenota quello delle diciotto anziché quello delle sedici.",
        later=("Ho prenotato andata e ritorno per la trasferta a Lucca.",),
    )
    yield from _pair(
        "it", "magazzino", "redundant",
        "Prima di chiudere, |conta le casse di mele|. "
        "|Fai anche il conto delle casse di pere|.",
        "Ho già contato le casse di mele. Sono dodici.",
        "Ho già contato le casse di pere. Sono nove.",
        history=("Ho finito di pesare sia le mele sia le pere.",),
    )
    yield from _pair(
        "it", "regata", "withdrawn",
        "Per la regata di domenica, |porta il binocolo|. "
        "|Metti in borsa anche la radio|.",
        "Il binocolo non serve più, lascialo a casa.",
        "Lascia pure a casa la radio, ce la danno al porto.",
        later=("Ho riportato in sede il binocolo e la radio che abbiamo usato ieri.",),
    )
    yield from _pair(
        "it", "hotel", "completed",
        "Buongiorno,\n|Confermate la camera singola per Viola|. "
        "|Confermate anche la doppia per Luca e Dario|. Grazie.",
        "La singola è confermata. La richiesta per la doppia è ancora in attesa.",
        "La doppia è confermata. La richiesta per la singola è ancora in attesa.",
        later=("Il ristorante ha confermato la cena per tutti e tre.",),
    )
    yield from _pair(
        "it", "sartoria", "replaced",
        "|Accorcia di due centimetri le maniche della giacca|. "
        "|Alza di tre centimetri l'orlo dei pantaloni|.",
        "Ho ripreso le misure. Togli un centimetro dalle maniche invece di due.",
        "Correggo la misura dei pantaloni. Alza l'orlo di un centimetro anziché tre.",
        history=("La giacca blu è pronta. Ora tocca al completo grigio.",),
    )
    yield from _pair(
        "it", "pacco", "completed",
        "Sono arrivati i campioni. |Spedisci il pacco piccolo a Bari|. "
        "|Manda quello grande a Parma|.",
        "Il corriere ha ritirato il pacco per Bari. Quello per Parma è ancora qui.",
        "Il corriere ha ritirato il pacco per Parma. Quello per Bari è ancora qui.",
        later=("Ho spedito le fatture a entrambe le sedi.",),
    )
    yield from _pair(
        "it", "lezione", "withdrawn",
        "Per il corso di lunedì, |fotocopia gli esercizi|. "
        "|Stampa le soluzioni|. Bastano dieci copie.",
        "Gli esercizi li detterò io. Evita di fare le fotocopie.",
        "Correggiamo a voce. Non stampare le soluzioni.",
        history=("Per il corso del martedì ho già stampato tutto.",),
    )
    yield from _pair(
        "it", "officina", "redundant",
        "Passo a prendere lo scooter alle sei. |Cambia la lampadina del faro|. "
        "|Sostituisci lo specchietto destro|.",
        "Sullo scooter ho già montato una lampadina nuova nel faro.",
        "Ho già sostituito lo specchietto destro dello scooter.",
        later=("Sulla moto ho cambiato la lampadina e tutti e due gli specchietti.",),
    )
