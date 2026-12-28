"""Generate the synthetic travel comparison pairs."""

import random
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta


LANGUAGES = ("en", "de", "fr", "it")
DOMAINS = ("calendar", "flights", "support")
SAMPLES_PER_LANGUAGE = 20
SEED = 481702
AIRPORT_STATUS_FAMILIES = {
    "flights_gate_change", "flights_boarding_time", "flights_arrival_estimate",
    "flights_carousel_change", "flights_connection_gate",
}


@dataclass(frozen=True)
class Scenario:
    domain: str
    family: str
    relation: str
    messages: dict[str, tuple[str, ...]]


def scenarios(domain, source):
    for block in source.strip().split("\n\n"):
        heading, *translations = block.splitlines()
        family, relation = heading.split()
        messages = {}
        for translation in translations:
            lang, *fields = translation.split("|")
            if lang in messages or len(fields) != 4:
                raise ValueError((family, lang, fields))
            messages[lang] = tuple(fields)
        if tuple(messages) != LANGUAGES or relation not in {"replace", "keep", "unrelated"}:
            raise ValueError((family, relation, tuple(messages)))
        yield Scenario(domain, f"{domain}_{family}", relation, messages)


CALENDAR = """
time_move replace
en|{topic} · {d}|The invite for {r1} has {time} in {room}. See you there.|New time for {topic}|Same date and room: {d}, {room}. The slot is now {time2} instead of {time}. Invite {r2}.
de|{topic} am {d}|Für {r1} ist {room} um {time} reserviert.|Neue Uhrzeit für {topic}|Am {d} bleibt es bei {room}. Beginn jetzt um {time2} statt um {time}. Termin {r2}.
fr|{topic} le {d}|L'invitation {r1} indique {time} en salle {room}.|Nouvel horaire pour {topic}|Le rendez-vous du {d} passe de {time} à {time2}. Salle {room}, invitation {r2}.
it|{topic} · {d}|L'invito {r1} è per le {time} in sala {room}.|Nuovo orario per {topic}|L'appuntamento del {d} passa dalle {time} alle {time2}. Sala {room}, invito {r2}.

room_move replace
en|Room booked for {topic}|Location for {d} at {time}: {room}. Event {r1}.|Room change: {topic}|Facilities moved event {r2} to room {room2}. Start time is still {time} on {d}.
de|Raum für {topic} gebucht|{d} um {time}, Raum {room}. Termin {r1}.|Raumwechsel für {topic}|Termin {r2} findet jetzt in Raum {room2} statt. Datum und Beginn bleiben beim {d} um {time}.
fr|Salle réservée pour {topic}|Le {d} à {time}, salle {room}. Événement {r1}.|Changement de salle : {topic}|La réunion {r2} aura lieu en salle {room2}. Début le {d} à {time}, comme prévu.
it|Sala prenotata per {topic}|Il {d} alle {time}, sala {room}. Evento {r1}.|Cambio sala per {topic}|L'evento {r2} si terrà in sala {room2}. L'orario resta {d} alle {time}.

organizer_handover replace
en|{topic}: calendar contact|For the meeting on {d} at {time}, the organizer is the office team. Event {r1}.|New calendar owner for {topic}|The planning team now owns invite {r2} for {d}, {time}. The office team has handed it over.
de|{topic}: Organisation|Für den Termin am {d} um {time} ist das Büroteam zuständig. Referenz {r1}.|Änderung im Kalendereintrag für {topic}|Das Planungsteam übernimmt Termin {r2} am {d} um {time} vom Büroteam.
fr|{topic} : personne à contacter|L'équipe du bureau organise la réunion du {d} à {time}, réf. {r1}.|Nouvelle équipe pour {topic}|L'équipe de planification reprend l'organisation du rendez-vous {r2}, le {d} à {time}.
it|{topic}: referente|La riunione del {d} alle {time} è organizzata dalla segreteria. Rif. {r1}.|Cambia il referente per {topic}|Il gruppo di pianificazione subentra alla segreteria per l'invito {r2} del {d} alle {time}.

occurrence_move replace
en|{topic} this week|This week's meeting is on {d} at {time}. Occurrence {r1}.|One date moved for {topic}|It's the {d} occurrence of {topic} that's moving. Meet on {d2} at {time} this week. Occurrence {r2}.
de|Diese Woche: {topic}|Der Termin für diese Woche ist für den {d} um {time} eingetragen. Einzeltermin {r1}.|Einmalige Verschiebung bei {topic}|Der Einzeltermin {r2} vom {d} findet diese Woche am {d2} um {time} statt.
fr|{topic} cette semaine|Séance de cette semaine le {d} à {time}. Occurrence {r1}.|Une seule date change pour {topic}|La séance {r2} prévue le {d} est reportée au {d2}, toujours à {time}.
it|{topic} questa settimana|Questa settimana ci vediamo il {d} alle {time}. Occorrenza {r1}.|{topic}: spostamento per questa settimana|La riunione {r2} del {d} si sposta al {d2}, sempre alle {time}.

series_move replace
en|Weekly {topic}|Starting {d}, {topic} repeats every week at {time} in {room}. Series {r1}.|New weekly time for {topic}|All meetings in series {r2} starting {d} now begin at {time2} in {room}.
de|{topic}: wöchentlicher Termin|Ab {d} treffen wir uns jede Woche um {time} in Raum {room}. Serie {r1}.|Neue Uhrzeit für die ganze Serie|{topic} beginnt ab {d} jede Woche um {time2} in Raum {room}. Serie {r2}.
fr|{topic} revient chaque semaine|À partir du {d}, rendez-vous chaque semaine à {time} en salle {room}. Série {r1}.|Nouvel horaire hebdomadaire pour {topic}|Dès le {d}, toutes les séances de la série {r2} commencent à {time2} en salle {room}.
it|Incontro settimanale: {topic}|Dal {d}, appuntamento ogni settimana alle {time} in sala {room}. Serie {r1}.|Nuovo orario settimanale per {topic}|Dal {d} tutte le riunioni della serie {r2} iniziano alle {time2} in sala {room}.

cancellation replace
en|{topic} on your calendar|Your calendar holds {d}, {time} for {topic} in {room}. Event {r1}.|Canceled: {topic}|The organizer canceled event {r2} on {d}. The slot at {time} is free again.
de|Kalendereintrag für {topic}|Am {d} ist um {time} Raum {room} für {topic} eingetragen. Termin {r1}.|Termin abgesagt: {topic}|Der Termin {r2} am {d} wurde abgesagt. Der Block um {time} ist jetzt frei.
fr|{topic} dans votre agenda|Créneau du {d} à {time} en salle {room}, événement {r1}.|Annulation de {topic}|L'événement {r2} du {d} est annulé. Le créneau de {time} est libéré.
it|{topic} in calendario|Appuntamento il {d} alle {time} in sala {room}. Evento {r1}.|Annullato: {topic}|L'evento {r2} del {d} è stato annullato. Si libera lo spazio delle {time}.

reinstatement replace
en|{topic} removed from calendar|The room booking fell through. Event {r1} on {d} at {time} is canceled.|{topic} is back on|Room {room} is available again. Event {r2} is back on the calendar for {d} at {time}.
de|{topic} aus dem Kalender entfernt|Die Raumbuchung ist geplatzt. Termin {r1} am {d} um {time} fällt aus.|{topic} findet doch statt|Raum {room} ist wieder frei. Termin {r2} steht wieder für den {d} um {time} im Kalender.
fr|{topic} retiré de l'agenda|La salle n'est plus disponible. Le rendez-vous {r1} du {d} à {time} est annulé.|{topic} est de nouveau prévu|La salle {room} s'est libérée. Le rendez-vous {r2} est rétabli le {d} à {time}.
it|{topic} rimosso dal calendario|La prenotazione della sala è saltata. Annullato l'evento {r1} del {d} alle {time}.|{topic} torna in calendario|La sala {room} è di nuovo disponibile. Ripristinato l'evento {r2} del {d} alle {time}.

successive_occurrences keep
en|{topic} · {d}|Calendar reminder for this week's meeting at {time} in {room}. Series {r1}.|{topic} · {week}|Calendar reminder for next week's meeting at {time} in {room}. Series {r2}.
de|{topic} am {d}|Erinnerung an das Treffen dieser Woche um {time} in Raum {room}. Serie {r1}.|{topic} am {week}|Erinnerung an das Treffen nächste Woche um {time} in Raum {room}. Serie {r2}.
fr|{topic} le {d}|Rappel pour la séance de cette semaine à {time} en salle {room}. Série {r1}.|{topic} le {week}|Rappel pour la séance de la semaine prochaine à {time} en salle {room}. Série {r2}.
it|{topic} · {d}|Promemoria per l'incontro di questa settimana alle {time} in sala {room}. Serie {r1}.|{topic} · {week}|Promemoria per l'incontro della prossima settimana alle {time} in sala {room}. Serie {r2}.

comment_after_invite keep
en|Invitation: {topic}|{d} at {time} in {room}. Hold the time for event {r1}.|New comment on {topic}|A participant commented on invite {r2}: {comment}
de|Einladung zu {topic}|Bitte den {d} um {time} freihalten, Raum {room}. Termin {r1}.|Neuer Kommentar zu {topic}|Kommentar zu Einladung {r2}: {comment}
fr|Invitation : {topic}|Bloquez le créneau du {d} à {time} en salle {room}. Événement {r1}.|Nouveau commentaire sur {topic}|Sur l'invitation {r2} : {comment}
it|Invito: {topic}|Tenete libero il {d} alle {time}, sala {room}. Evento {r1}.|Nuovo commento su {topic}|Sull'invito {r2} è arrivato un commento: {comment}

agenda_and_move keep
en|Agenda attached for {topic}|The agenda for event {r1} includes {agenda_item}. Keep the attached copy for the meeting.|Room change for {topic}|On {d} we'll meet at {time} in {room2} instead of {room}. Event {r2}.
de|Tagesordnung zu {topic}|Der Anhang zu Termin {r1} enthält {agenda_item}. Bitte die Tagesordnung zum Treffen mitbringen.|{topic} in einem anderen Raum|Am {d} treffen wir uns um {time} in Raum {room2} statt in Raum {room}. Termin {r2}.
fr|Ordre du jour pour {topic}|La pièce jointe de l'événement {r1} reprend {agenda_item}. Gardez-la pour la réunion.|{topic} change de salle|Le {d} à {time}, rendez-vous en salle {room2} au lieu de {room}. Événement {r2}.
it|Ordine del giorno per {topic}|L'allegato all'evento {r1} contiene {agenda_item}. Conservatelo per la riunione.|Nuova sala per {topic}|Il {d} alle {time} ci vediamo in sala {room2} anziché in {room}. Evento {r2}.

exception_and_series keep
en|Weekly series: {topic}|First meeting on {d}, then weekly at {time} in {room}. Series {r1}.|Exception for {topic} on {week}|Only the {week} meeting starts at {time2}. The weekly series {r2} still uses {time} for the other dates.
de|{topic}: Terminserie|Erstes Treffen am {d}, danach jede Woche um {time} in Raum {room}. Serie {r1}.|Ausnahme am {week} für {topic}|Nur der Termin am {week} beginnt um {time2}. Die übrigen Termine der Serie {r2} bleiben bei {time}.
fr|{topic} : rendez-vous hebdomadaire|Première séance le {d}, puis chaque semaine à {time} en salle {room}. Série {r1}.|Horaire exceptionnel pour {topic} le {week}|Seule la séance du {week} passe à {time2}. Les autres dates de la série {r2} restent à {time}.
it|{topic}: appuntamento settimanale|Primo incontro il {d}, poi ogni settimana alle {time} in sala {room}. Serie {r1}.|Deroga per {topic} del {week}|Solo l'incontro del {week} inizia alle {time2}. Le altre date della serie {r2} restano alle {time}.

parallel_sessions keep
en|{topic} · first group|First group at {time} on {d}, room {room}. Keep your invite {r1} for this session.|{topic} · second group|Second group meets at {time2} on {d} in room {room}. Use the separate invite {x2} for this session.
de|{topic} · erste Gruppe|Die erste Gruppe trifft sich am {d} um {time} in {room}. Einladung {r1}.|{topic} · zweite Gruppe|Die zweite Gruppe trifft sich am {d} um {time2} in {room}. Eigene Einladung {x2}.
fr|{topic} · premier groupe|Le premier groupe se retrouve le {d} à {time} en salle {room}. Invitation {r1}.|{topic} · deuxième groupe|Le deuxième groupe se retrouve le {d} à {time2} en salle {room}. Invitation distincte {x2}.
it|{topic} · primo gruppo|Il primo gruppo si incontra il {d} alle {time} in sala {room}. Invito {r1}.|{topic} · secondo gruppo|Il secondo gruppo si incontra il {d} alle {time2} in sala {room}. Invito separato {x2}.

same_room unrelated
en|{topic} in {room}|Room {room} is booked for the {topic} session on {d} at {time}. Reference {r1}.|{room} maintenance window|Facilities has reserved {room} on {week} at {time} to test the ventilation. Work order {x2}.
de|{topic} in Raum {room}|Raum {room} ist am {d} um {time} für {topic} gebucht. Referenz {r1}.|Wartung in Raum {room}|Die Haustechnik prüft am {week} um {time} die Lüftung in Raum {room}. Auftrag {x2}.
fr|{topic} en salle {room}|Réservation de la salle {room} pour {topic} le {d} à {time}. Réf. {r1}.|Maintenance de la salle {room}|Le service technique a réservé la salle {room} le {week} à {time} pour vérifier la ventilation. Bon {x2}.
it|{topic} in sala {room}|La sala {room} è prenotata per {topic} il {d} alle {time}. Rif. {r1}.|Manutenzione in sala {room}|I tecnici hanno prenotato la sala {room} il {week} alle {time} per controllare la ventilazione. Ordine {x2}.

same_subject unrelated
en|Review · {d}|Review the venue budget at {time} in room {room}. Finance calendar, {r1}.|Review · {d}|Check translations for next month's release at {time} in room {room2}. Localization calendar, {x2}.
de|Besprechung · {d}|Um {time} geht es in Raum {room} um das Budget für den Veranstaltungsort. Finanzkalender, {r1}.|Besprechung · {d}|Um {time} prüfen wir in Raum {room2} die Übersetzungen für das nächste Release. Übersetzungskalender, {x2}.
fr|Point de suivi · {d}|Revue du budget de location à {time} en salle {room}. Calendrier Finances, {r1}.|Point de suivi · {d}|Vérification des traductions de la prochaine version à {time} en salle {room2}. Calendrier Traduction, {x2}.
it|Riunione · {d}|Verifica del budget per la sede alle {time} in sala {room}. Calendario finanza, {r1}.|Riunione · {d}|Controllo delle traduzioni per la prossima versione alle {time} in sala {room2}. Calendario traduzioni, {x2}.

shared_calendar unrelated
en|Reminder for {d}: {topic}|The staff calendar has {topic} at {time} in {room}. Event {r1}.|Reminder for {d}: lift inspection|The staff calendar has a lift inspection in the east building at {time2}. Service slot {x2}.
de|Erinnerung für {d}: {topic}|Im Teamkalender steht {topic} um {time} in Raum {room}. Termin {r1}.|Erinnerung für {d}: Aufzugprüfung|Im Teamkalender steht die Aufzugprüfung im Ostgebäude um {time2}. Wartungstermin {x2}.
fr|Rappel pour le {d} : {topic}|L'agenda du personnel indique {topic} à {time} en salle {room}. Événement {r1}.|Rappel pour le {d} : contrôle de l'ascenseur|L'agenda du personnel indique le contrôle de l'ascenseur du bâtiment est à {time2}. Intervention {x2}.
it|Promemoria per il {d}: {topic}|Il calendario del personale riporta {topic} alle {time} in sala {room}. Evento {r1}.|Promemoria per il {d}: verifica ascensore|Il calendario del personale riporta la verifica dell'ascensore nell'edificio est alle {time2}. Intervento {x2}.
"""


FLIGHTS = """
gate_change replace
en|{f1} boarding gate|Your flight to {dest} on {d} boards at gate {gate}. Reservation {r1}.|Please go to gate {gate2}|Gate change for {f2} to {dest} on {d}. The departure time is still {time}. Ref {r2}.
de|Gate für {f1}|Ihr Flug nach {dest} am {d} hat Gate {gate}. Buchung {r1}.|Bitte zu Gate {gate2}|Neues Gate für {f2} nach {dest} am {d}. Abflug weiterhin um {time}. Buchung {r2}.
fr|Porte d'embarquement pour {f1}|Le vol pour {dest} du {d} embarque porte {gate}. Réservation {r1}.|Rendez-vous porte {gate2}|Nouvelle porte pour {f2} à destination de {dest} le {d}. Le départ reste prévu à {time}. Réf. {r2}.
it|Gate per {f1}|Il volo per {dest} del {d} imbarca al gate {gate}. Prenotazione {r1}.|Raggiungi il gate {gate2}|Cambio gate per {f2} del {d} per {dest}. La partenza resta alle {time}. Rif. {r2}.

boarding_time replace
en|Boarding starts at {time}|For {f1} from {o} to {dest} on {d}, boarding is set for {time}. Ref {r1}.|Boarding time revised for {f2}|We now expect to start boarding at {time2} on {d}. {o} to {dest}, reference {r2}.
de|Einsteigen ab {time}|Das Boarding für {f1} am {d} von {o} nach {dest} beginnt um {time}. Buchung {r1}.|Boarding für {f2} später|Der Einstieg für {o} nach {dest} ist am {d} jetzt ab {time2} vorgesehen. Buchung {r2}.
fr|Embarquement à {time}|Pour {f1} de {o} à {dest} le {d}, début de l'embarquement à {time}. Réf. {r1}.|Nouvelle heure d'embarquement pour {f2}|L'embarquement pour {o} à {dest} commence désormais à {time2} le {d}. Réf. {r2}.
it|Imbarco dalle {time}|L'imbarco del volo {f1} da {o} a {dest} del {d} inizia alle {time}. Rif. {r1}.|L'imbarco di {f2} slitta|Per il volo del {d} da {o} a {dest} l'imbarco inizierà alle {time2}. Rif. {r2}.

checkin_terminal replace
en|Where to check in for {f1}|At {o}, check-in for the {d} departure uses Terminal {terminal}. Booking {r1}.|Check-in moved to Terminal {terminal2}|Use Terminal {terminal2} at {o} for all check-in desks for {f2} on {d}. Booking {r2}.
de|Check-in für {f1}|Am {d} liegt der Check-in am Flughafen {o} in Terminal {terminal}. Buchung {r1}.|Check-in jetzt in Terminal {terminal2}|Für {f2} am {d} befinden sich alle Check-in-Schalter in {o} jetzt in Terminal {terminal2}. Buchung {r2}.
fr|Où s'enregistrer pour {f1}|À {o}, l'enregistrement du vol du {d} se fait au terminal {terminal}. Dossier {r1}.|Enregistrement déplacé au terminal {terminal2}|Tous les comptoirs du vol {f2} du {d} se trouvent désormais au terminal {terminal2} de {o}. Dossier {r2}.
it|Dove fare il check-in per {f1}|A {o} il check-in del volo del {d} è al terminal {terminal}. Prenotazione {r1}.|Check-in spostato al terminal {terminal2}|Tutti i banchi per {f2} del {d} sono ora al terminal {terminal2} di {o}. Prenotazione {r2}.

full_itinerary replace
en|Schedule for booking {r1}|{d}: {f1} {o}–{dest}, departs {time}. Then {next_f} {dest}–{end}, departs {connection}. Times local.|Revised schedule for {r2}|{d}: {f2} {o}–{dest}, departs {time2}. Then {next_f} {dest}–{end}, departs {connection}. Times local.
de|Flugzeiten für Buchung {r1}|{d}: {f1} von {o} nach {dest}, ab {time}. Weiter mit {next_f} nach {end}, ab {connection}. Alle Zeiten sind Ortszeiten.|Aktualisierte Flugzeiten für {r2}|{d}: {f2} von {o} nach {dest}, ab {time2}. Weiter mit {next_f} nach {end}, ab {connection}. Alle Zeiten sind Ortszeiten.
fr|Horaires du dossier {r1}|Le {d}, {f1} de {o} à {dest}, départ {time}. Puis {next_f} pour {end}, départ {connection}. Heures locales.|Horaires modifiés pour {r2}|Le {d}, {f2} de {o} à {dest}, départ {time2}. Puis {next_f} pour {end}, départ {connection}. Heures locales.
it|Orari per la prenotazione {r1}|Il {d}, {f1} da {o} a {dest} alle {time}. Poi {next_f} per {end} alle {connection}. Orari locali.|Orari aggiornati per {r2}|Il {d}, {f2} da {o} a {dest} alle {time2}. Poi {next_f} per {end} alle {connection}. Orari locali.

arrival_estimate replace
en|Estimated arrival at {dest}|{f1} on {d} is currently due at {time} local. Status for {r1}.|Flight status for {f2}|The forecast arrival at {dest} has moved to {time2} local on {d}. Status for {r2}.
de|Voraussichtliche Ankunft in {dest}|{f1} am {d} wird derzeit um {time} Ortszeit erwartet. Status zu {r1}.|Flugstatus für {f2}|Die erwartete Ankunft in {dest} ist jetzt am {d} um {time2} Ortszeit. Status zu {r2}.
fr|Arrivée prévue à {dest}|Le vol {f1} du {d} est attendu à {time}, heure locale. Suivi du dossier {r1}.|Suivi du vol {f2}|L'arrivée à {dest} est désormais prévue à {time2} le {d}, heure locale. Dossier {r2}.
it|Arrivo previsto a {dest}|Il volo {f1} del {d} è atteso alle {time}, ora locale. Stato di {r1}.|Stato del volo {f2}|L'arrivo a {dest} è ora previsto alle {time2} del {d}, ora locale. Prenotazione {r2}.

carousel_change replace
en|Bags from {f1}|Collect checked bags at belt {belt} after arrival at {dest} on {d}. Ref {r1}.|Bag belt update at {dest}|Bags from {f2} on {d} will come out on belt {belt2} instead. Ref {r2}.
de|Gepäck von {f1}|Ihr Aufgabegepäck kommt am {d} nach der Landung in {dest} auf Band {belt}. Buchung {r1}.|Neues Gepäckband in {dest}|Das Gepäck von {f2} am {d} kommt nun auf Band {belt2}. Buchung {r2}.
fr|Bagages du vol {f1}|À l'arrivée à {dest} le {d}, récupérez les bagages sur le tapis {belt}. Réf. {r1}.|Changement de tapis à {dest}|Les bagages du vol {f2} du {d} arriveront sur le tapis {belt2}. Réf. {r2}.
it|Bagagli del volo {f1}|All'arrivo a {dest} il {d}, ritira i bagagli al nastro {belt}. Rif. {r1}.|Cambio nastro a {dest}|I bagagli del volo {f2} del {d} arriveranno al nastro {belt2}. Rif. {r2}.

flight_status_restored replace
en|Status: {f1} canceled|The scheduled departure from {o} on {d} is canceled. Booking {r1} remains open while we review the schedule.|{f2} reinstated for {d}|The cancellation has been withdrawn. {o} to {dest} is scheduled to leave at {time}. Booking {r2} is active.
de|Flugstatus: {f1} gestrichen|Der Abflug ab {o} am {d} ist gestrichen. Buchung {r1} bleibt offen, solange wir den Flugplan prüfen.|{f2} findet am {d} statt|Die Streichung wurde zurückgenommen. Der Abflug von {o} nach {dest} ist um {time} geplant. Buchung {r2} ist aktiv.
fr|Vol {f1} annulé|Le départ de {o} du {d} est annulé. Le dossier {r1} reste ouvert pendant la vérification du programme.|Vol {f2} rétabli pour le {d}|Le vol est remis au programme. Départ de {o} vers {dest} à {time}. La réservation {r2} est active.
it|Volo {f1} cancellato|La partenza da {o} del {d} è cancellata. La prenotazione {r1} resta aperta durante la verifica degli orari.|Ripristinato il volo {f2} del {d}|Il volo da {o} a {dest} è di nuovo previsto alle {time}. La prenotazione {r2} è attiva.

connection_gate keep
en|Gate update for booking {r1}|{f1} from {o} to {dest} on {d} boards at {gate}.|Gate update for booking {r2}|Your connection on {d}, {next_f} from {dest} to {end}, boards at {gate2}.
de|Gate-Info zu Buchung {r1}|Für {f1} am {d} von {o} nach {dest} ist Gate {gate} vorgesehen.|Gate-Info zu Buchung {r2}|Ihr Anschluss am {d}, {next_f} von {dest} nach {end}, geht von Gate {gate2}.
fr|Porte pour la réservation {r1}|Le vol {f1} de {o} à {dest} le {d} embarque porte {gate}.|Porte pour la réservation {r2}|Votre correspondance du {d}, {next_f} de {dest} à {end}, embarque porte {gate2}.
it|Gate per la prenotazione {r1}|Il volo {f1} del {d} da {o} a {dest} imbarca al gate {gate}.|Gate per la prenotazione {r2}|La coincidenza del {d}, {next_f} da {dest} a {end}, imbarca al gate {gate2}.

ticket_and_schedule keep
en|E-ticket for booking {r1}|Your ticket receipt is attached for the {d} flight from {o} to {dest}. Ticket no. {ticket}.|New departure time · {r2}|{f2} from {o} to {dest} on {d} now leaves at {time2}. Your issued ticket remains valid.
de|E-Ticket zu Buchung {r1}|Der Ticketbeleg für den Flug am {d} von {o} nach {dest} ist im Anhang. Ticketnummer {ticket}.|Neue Abflugzeit · {r2}|{f2} von {o} nach {dest} startet am {d} jetzt um {time2}. Das ausgestellte Ticket gilt weiterhin.
fr|Billet électronique du dossier {r1}|Le reçu de votre billet du {d} de {o} à {dest} est en pièce jointe. Billet nº {ticket}.|Nouvelle heure de départ · {r2}|Le vol {f2} de {o} à {dest} part désormais à {time2} le {d}. Votre billet reste valable.
it|Biglietto elettronico · {r1}|In allegato la ricevuta del biglietto del {d} da {o} a {dest}. Biglietto n. {ticket}.|Nuovo orario di partenza · {r2}|Il volo {f2} da {o} a {dest} del {d} partirà alle {time2}. Il biglietto emesso resta valido.

seat_and_terminal keep
en|Seat confirmed for {f1}|Seat {seat} is confirmed on your {d} flight from {o}. Booking {r1}.|Terminal change for {f2}|Check in at Terminal {terminal2} on {d} at {o}. Booking {r2}.
de|Sitzplatz für {f1} bestätigt|Platz {seat} ist für Ihren Flug ab {o} am {d} bestätigt. Buchung {r1}.|Terminalwechsel für {f2}|Der Check-in am {d} in {o} findet in Terminal {terminal2} statt. Buchung {r2}.
fr|Siège confirmé pour {f1}|Le siège {seat} est confirmé sur votre vol au départ de {o} le {d}. Dossier {r1}.|Nouveau terminal pour {f2}|Enregistrez-vous au terminal {terminal2} de {o} le {d}. Dossier {r2}.
it|Posto confermato su {f1}|Il posto {seat} è confermato sul volo da {o} del {d}. Prenotazione {r1}.|Cambio terminal per {f2}|Il check-in del {d} a {o} si fa al terminal {terminal2}. Prenotazione {r2}.

baggage_receipt_and_refund keep
en|Receipt for extra baggage|Your {price} payment receipt for the extra bag on booking {r1} is attached.|Refund request received · {r2}|We opened request {x2} for the bag fee. We need your receipt to review it.
de|Beleg für Zusatzgepäck|Der Zahlungsbeleg über {price} für das Zusatzgepäck zu Buchung {r1} ist im Anhang.|Erstattungsantrag eingegangen · {r2}|Wir haben Antrag {x2} für die Gepäckgebühr angelegt. Zur Prüfung benötigen wir Ihren Beleg.
fr|Reçu pour le bagage supplémentaire|Le reçu de {price} pour le bagage supplémentaire de la réservation {r1} est joint.|Demande de remboursement reçue · {r2}|Nous avons ouvert le dossier {x2} pour les frais de bagage. Il nous faut votre reçu pour l'examiner.
it|Ricevuta per il bagaglio extra|Alleghiamo la ricevuta di {price} per il bagaglio extra della prenotazione {r1}.|Richiesta di rimborso ricevuta · {r2}|Abbiamo aperto la pratica {x2} per la tariffa bagaglio. Per esaminarla ci serve la ricevuta.

document_action_and_delay keep
en|Action needed for {f1} on {d}|Bring the original entry permit to the counter at {o}. We still need to check it for booking {r1}.|{f2} delay notice|The departure on {d} from {o} will be at {time2}. Booking {r2}.
de|{f1} am {d}: Dokument vorlegen|Bitte die Einreisegenehmigung im Original zum Schalter in {o} mitbringen. Sie muss für Buchung {r1} noch geprüft werden.|Verspätung für {f2}|Der Abflug am {d} ab {o} verschiebt sich auf {time2}. Buchung {r2}.
fr|{f1} le {d} : document à présenter|Présentez l'original de l'autorisation d'entrée au comptoir de {o}. Il reste à le vérifier pour le dossier {r1}.|Retard du vol {f2}|Le départ de {o} le {d} est repoussé à {time2}. Dossier {r2}.
it|{f1} del {d}: documento da presentare|Porta al banco di {o} l'originale del permesso d'ingresso. Dobbiamo ancora verificarlo per la prenotazione {r1}.|Ritardo del volo {f2}|La partenza da {o} del {d} è rinviata alle {time2}. Prenotazione {r2}.

shared_airport unrelated
en|Departure notice at {dest}|Your flight {next_f} to {end} on {d} leaves at {connection}. Booking {r1}.|Lost property at {dest}|The airport desk logged an umbrella found in the arrivals café last week. Claim file {x2}.
de|Abflughinweis für {dest}|Ihr Flug {next_f} nach {end} am {d} startet um {connection}. Buchung {r1}.|Fundsache in {dest}|Letzte Woche wurde ein Schirm im Café in der Ankunftshalle gefunden. Fundmeldung {x2}.
fr|Départ depuis {dest}|Votre vol {next_f} pour {end} le {d} part à {connection}. Réservation {r1}.|Objet trouvé à {dest}|Le bureau de l'aéroport a enregistré un parapluie trouvé au café des arrivées la semaine dernière. Dossier {x2}.
it|Partenza da {dest}|Il volo {next_f} per {end} del {d} parte alle {connection}. Prenotazione {r1}.|Oggetto smarrito a {dest}|L'ufficio aeroportuale ha registrato un ombrello trovato la settimana scorsa al bar degli arrivi. Pratica {x2}.

flight_number_reused unrelated
en|{f1} · seat assignment for {d}|Seat {seat} for {o} to {dest}, conference trip, booking {r1}.|{f2} · check-in for {far}|Online check-in opens the day before your holiday flight from {o} to {dest} on {far}. Holiday booking {x2}.
de|{f1} · Sitzplatz am {d}|Platz {seat} für {o} nach {dest}, Konferenzreise, Buchung {r1}.|{f2} · Check-in am {far}|Der Online-Check-in für die Urlaubsreise von {o} nach {dest} am {far} öffnet am Vortag. Buchung {x2}.
fr|{f1} · siège pour le {d}|Siège {seat} de {o} à {dest}, voyage professionnel, dossier {r1}.|{f2} · enregistrement pour le {far}|L'enregistrement en ligne ouvre la veille de votre vol de vacances de {o} à {dest} le {far}. Dossier {x2}.
it|{f1} · posto assegnato per il {d}|Posto {seat} da {o} a {dest}, trasferta per il convegno, prenotazione {r1}.|{f2} · check-in per il {far}|Il check-in online per il viaggio di vacanza da {o} a {dest} del {far} apre il giorno prima. Prenotazione {x2}.

similar_reference unrelated
en|Booking confirmation {r1}|The conference trip on {d} is booked on {f1}, {o} to {dest}.|Booking confirmation {x1}|Your guests' trip on {d} is booked on {next_f}, {end} to {dest}.
de|Buchungsbestätigung {r1}|Die Reise zur Konferenz am {d} ist auf {f1} von {o} nach {dest} gebucht.|Buchungsbestätigung {x1}|Die Reise Ihrer Gäste am {d} ist auf {next_f} von {end} nach {dest} gebucht.
fr|Confirmation de réservation {r1}|Le trajet pour le congrès du {d} est réservé sur {f1}, de {o} à {dest}.|Confirmation de réservation {x1}|Le trajet de vos invités pour le {d} est réservé sur {next_f}, de {end} à {dest}.
it|Conferma prenotazione {r1}|Il viaggio per il convegno del {d} è prenotato su {f1}, da {o} a {dest}.|Conferma prenotazione {x1}|Il viaggio dei tuoi ospiti del {d} è prenotato su {next_f}, da {end} a {dest}.
"""


SUPPORT = """
queue_transfer replace
en|Case {r1} has an owner|The {product} case is with {queue}. This is a routing notice.|Ownership update for {r2}|{queue2} took over the {product} case from {queue}. The new team will reply here.
de|Ticket {r1} wurde zugeteilt|Der Fall zu {product} liegt bei {queue}.|Neue Zuständigkeit für {r2}|{queue2} übernimmt den Fall zu {product} von {queue}. Das Team antwortet in diesem Ticket.
fr|Le dossier {r1} a été attribué|L'équipe {queue} suit votre dossier sur {product}.|Nouvelle attribution pour {r2}|L'équipe {queue2} reprend le dossier sur {product} à la place de {queue}. Elle répondra ici.
it|Assegnata la pratica {r1}|Il team {queue} segue la pratica su {product}.|Nuova assegnazione per {r2}|Il team {queue2} subentra a {queue} per la pratica su {product}. Ti risponderà qui.

incident_recovery replace
en|Incident {r1}: {issue}|We can reproduce the problem in {product} and are working on a fix.|Resolved: {issue}|The fix is live for {product} and monitoring shows normal operation. Incident {r2} is closed.
de|Störung {r1}: {issue}|Wir konnten das Problem in {product} nachstellen und arbeiten an der Behebung.|Störung behoben: {issue}|Die Korrektur für {product} ist aktiv. Der Betrieb läuft wieder normal. Störung {r2} ist geschlossen.
fr|Incident {r1} : {issue}|Nous avons reproduit le problème dans {product}. La correction est en cours.|Incident résolu : {issue}|Le correctif de {product} est en service. Le suivi confirme un retour à la normale. Incident {r2} clos.
it|Incidente {r1}: {issue}|Abbiamo riprodotto il problema in {product} e stiamo lavorando a una correzione.|Incidente risolto: {issue}|La correzione per {product} è attiva e i controlli indicano che il servizio funziona. Incidente {r2} chiuso.

answer_correction replace
en|Re: retention in {product} [{r1}]|The answer for your workspace is {days} days. The window is the same for each project in the workspace.|Correction to {r2}|I checked the workspace settings. The retention window is {days2} days for every project. I quoted the old limit in my earlier reply.
de|AW: Aufbewahrung in {product} [{r1}]|Für Ihren Arbeitsbereich gelten {days} Tage. Die Frist gilt für alle Projekte dort.|Korrektur zu {r2}|Ich habe die Einstellungen geprüft. Alle Projekte werden {days2} Tage aufbewahrt. In meiner ersten Antwort stand die alte Frist.
fr|Re : durée de conservation dans {product} [{r1}]|La durée est de {days} jours pour tous les projets de votre espace.|Rectification pour {r2}|Après vérification, tous les projets de votre espace sont conservés {days2} jours. J'avais indiqué l'ancienne durée.
it|R: conservazione in {product} [{r1}]|Per tutti i progetti del tuo spazio vale il periodo di {days} giorni.|Rettifica per {r2}|Ho verificato le impostazioni. Tutti i progetti vengono conservati per {days2} giorni. Nella prima risposta avevo indicato il limite precedente.

reply_deadline replace
en|Case {r1}: expected reply|For the question about {product}, we expect to reply by {d} at {time}.|New reply estimate for {r2}|The estimated reply for the {product} question has moved to {d2} at {time2}.
de|Ticket {r1}: voraussichtliche Antwort|Zu Ihrer Frage zu {product} erwarten wir eine Antwort bis {d} um {time}.|Neue Prognose für Ticket {r2}|Wir rechnen bei Ihrer Frage zu {product} nun mit einer Antwort bis {d2} um {time2}.
fr|Dossier {r1} : délai de réponse|Nous prévoyons de répondre à votre question sur {product} d'ici le {d} à {time}.|Nouveau délai pour le dossier {r2}|La réponse à votre question sur {product} est désormais prévue pour le {d2} à {time2}.
it|Pratica {r1}: tempi di risposta|Contiamo di rispondere alla domanda su {product} entro il {d} alle {time}.|Nuovo termine per la pratica {r2}|La risposta alla domanda su {product} è ora prevista per il {d2} alle {time2}.

repair_estimate replace
en|Repair estimate · {r1}|The workshop expects to finish by {d}. This estimate is for asset {asset}.|Workshop update · {r2}|Parts came in sooner than expected. The repair for asset {asset} should finish on {earlier}.
de|Reparaturtermin · {r1}|Die Werkstatt rechnet damit, Gerät {asset} bis zum {d} fertigzustellen.|Neuer Stand aus der Werkstatt · {r2}|Die Teile sind früher angekommen. Gerät {asset} soll schon am {earlier} fertig sein.
fr|Estimation de réparation · {r1}|L'atelier pense terminer la réparation de l'appareil {asset} d'ici le {d}.|Des nouvelles de l'atelier · {r2}|Les pièces sont arrivées plus tôt que prévu. L'appareil {asset} devrait être prêt le {earlier}.
it|Stima per la riparazione · {r1}|L'officina prevede di finire la riparazione del dispositivo {asset} entro il {d}.|Aggiornamento dall'officina · {r2}|I ricambi sono arrivati prima del previsto. Il dispositivo {asset} dovrebbe essere pronto il {earlier}.

case_reopened replace
en|Case {r1} closed|The case about {issue} in {product} was closed in the queue. No resolution was sent.|Case {r2} reopened|We've reopened your case about {issue} in {product} and assigned it for investigation.
de|Ticket {r1} geschlossen|Der Fall zu {issue} in {product} wurde in der Warteschlange geschlossen. Eine Lösung wurde nicht verschickt.|Ticket {r2} wieder geöffnet|Wir haben den Fall zu {issue} in {product} wieder geöffnet und zur Prüfung zugewiesen.
fr|Dossier {r1} fermé|Le dossier sur « {issue} » dans {product} a été fermé dans la file. Aucune solution n'a été envoyée.|Dossier {r2} rouvert|Nous avons rouvert le dossier sur « {issue} » dans {product} et l'avons transmis pour analyse.
it|Pratica {r1} chiusa|La pratica «{issue}» in {product} è stata chiusa nella coda senza inviare una soluzione.|Pratica {r2} riaperta|Abbiamo riaperto e assegnato per verifica la pratica «{issue}» in {product}.

incident_scope replace
en|Scope update for incident {r1}|Current impact for {issue}: {product} and {product2}. Both services are under investigation.|Incident {r2}: corrected impact|Only {product} has {issue}. The alert for {product2} was a false positive. We're investigating {product}.
de|Betroffene Dienste bei Störung {r1}|Aktueller Umfang für {issue}: {product} und {product2}. Wir prüfen beide Dienste.|Korrigierter Umfang für Störung {r2}|{issue} tritt nur in {product} auf. Die Meldung für {product2} war ein Fehlalarm. Wir prüfen {product}.
fr|Services touchés par l'incident {r1}|Périmètre actuel de « {issue} » : {product} et {product2}. Nous vérifions les deux services.|Périmètre corrigé pour l'incident {r2}|Seul {product} est touché par « {issue} ». L'alerte pour {product2} était erronée. Nous poursuivons l'analyse de {product}.
it|Servizi coinvolti nell'incidente {r1}|Ambito attuale per «{issue}»: {product} e {product2}. Stiamo verificando entrambi i servizi.|Ambito corretto per l'incidente {r2}|«{issue}» riguarda solo {product}. L'avviso per {product2} era errato. Continuiamo a verificare {product}.

separate_answers keep
en|Re: two questions about {product} · {r1}|On retention, projects stay in the archive for {days} days after removal.|Re: two questions about {product} · {r2}|On downloads, {export_answer}.
de|AW: Zwei Fragen zu {product} · {r1}|Zur Aufbewahrung: Gelöschte Projekte bleiben {days} Tage im Archiv.|AW: Zwei Fragen zu {product} · {r2}|Zum Download: {export_answer}.
fr|Re : deux questions sur {product} · {r1}|Pour la conservation, les projets supprimés restent {days} jours dans les archives.|Re : deux questions sur {product} · {r2}|Pour le téléchargement, {export_answer}.
it|R: due domande su {product} · {r1}|Per la conservazione, i progetti eliminati restano in archivio per {days} giorni.|R: due domande su {product} · {r2}|Per il download, {export_answer}.

answer_and_closure keep
en|Agent reply for {r1}|To find the report for {product}, open Activity and select the event date. The report stays available for {days} days.|Case {r2} is closed|The support case for the {product} report is closed. You can reopen it if the issue comes back.
de|Antwort auf Ticket {r1}|Den Bericht für {product} finden Sie unter Aktivität, wenn Sie das Datum des Ereignisses auswählen. Er ist {days} Tage verfügbar.|Ticket {r2} geschlossen|Das Ticket zum Bericht in {product} ist geschlossen. Bei Bedarf können Sie es wieder öffnen.
fr|Réponse pour le dossier {r1}|Pour retrouver le rapport sur {product}, ouvrez Activité et sélectionnez la date de l'événement. Le rapport reste disponible {days} jours.|Clôture du dossier {r2}|Le dossier sur le rapport de {product} est clos. Vous pourrez le rouvrir si le problème revient.
it|Risposta alla pratica {r1}|Per trovare il rapporto di {product}, apri Attività e seleziona la data dell'evento. Il rapporto resta disponibile per {days} giorni.|Pratica {r2} chiusa|La pratica sul rapporto di {product} è chiusa. Puoi riaprirla se il problema si ripresenta.

evidence_and_timing keep
en|We need one more detail · {r1}|Please attach a screenshot of {issue} in {product} with the timestamp visible. We don't have it yet.|Timing update for {r2}|Your {product} case has joined the specialist queue. We expect an initial reply by {d2}.
de|Noch eine Angabe nötig · {r1}|Bitte fügen Sie einen Screenshot zu {issue} in {product} bei, auf dem der Zeitstempel zu sehen ist. Der Screenshot fehlt noch.|Neue Zeitangabe für {r2}|Der Fall zu {product} liegt beim Fachteam. Wir erwarten eine erste Antwort bis {d2}.
fr|Une précision nous manque · {r1}|Merci de joindre une capture du problème « {issue} » dans {product}, avec l'heure visible. Nous ne l'avons pas reçue.|Nouveau délai pour {r2}|Le dossier sur {product} a rejoint la file des spécialistes. Première réponse prévue d'ici le {d2}.
it|Ci serve ancora un dettaglio · {r1}|Allega una schermata del problema «{issue}» in {product} con l'orario visibile. Non l'abbiamo ancora ricevuta.|Aggiornamento sui tempi · {r2}|La pratica su {product} è nella coda degli specialisti. Prevediamo una prima risposta entro il {d2}.

parallel_cases keep
en|Re: {issue} in {product}|Site {unit} is back up after the restart. Support case {r1}.|Re: {issue} in {product}|Site {unit2} is still affected by the same incident. We'll post the next check in case {x2}.
de|AW: {issue} in {product}|Standort {unit} ist nach dem Neustart wieder erreichbar. Ticket {r1}.|AW: {issue} in {product}|Standort {unit2} ist von derselben Störung noch betroffen. Das nächste Prüfergebnis kommt in Ticket {x2}.
fr|Re : {issue} dans {product}|Le site {unit} est de nouveau en service après le redémarrage. Dossier {r1}.|Re : {issue} dans {product}|Le site {unit2} reste touché par le même incident. Le prochain résultat sera publié dans le dossier {x2}.
it|R: {issue} in {product}|Il sito {unit} è di nuovo operativo dopo il riavvio. Pratica {r1}.|R: {issue} in {product}|Il sito {unit2} risente ancora dello stesso incidente. Il prossimo controllo sarà aggiornato nella pratica {x2}.

receipt_and_pickup keep
en|Repair payment receipt · {r1}|Your {price} receipt for asset {asset} is attached. Keep it for your records.|Item ready for pickup · {r2}|Asset {asset} can be collected from the service desk on {d} after {time}.
de|Zahlungsbeleg zur Reparatur · {r1}|Der Beleg über {price} für Gerät {asset} ist im Anhang.|Abholung möglich · {r2}|Gerät {asset} kann am {d} ab {time} am Serviceschalter abgeholt werden.
fr|Reçu de réparation · {r1}|Le reçu de {price} pour l'appareil {asset} est joint. Gardez-le pour vos dossiers.|Appareil disponible · {r2}|Vous pouvez récupérer l'appareil {asset} au comptoir le {d} à partir de {time}.
it|Ricevuta della riparazione · {r1}|Alleghiamo la ricevuta di {price} per il dispositivo {asset}.|Dispositivo pronto per il ritiro · {r2}|Puoi ritirare il dispositivo {asset} allo sportello il {d} dopo le {time}.

ambiguous_case_scope keep
en|Re: {issue}|Support has an open investigation into {issue} in {product}. The service desk is reviewing recent reports.|Re: {issue}|A reported instance of {issue} in {product} is marked resolved. The change appeared in today's service desk digest.
de|AW: {issue}|Der Support untersucht {issue} in {product}. Der Support prüft die letzten Meldungen.|AW: {issue}|Eine Meldung zu {issue} in {product} ist als gelöst markiert. Das steht in der heutigen Supportübersicht.
fr|Re : {issue}|L'assistance enquête sur « {issue} » dans {product}. L'équipe examine les derniers signalements.|Re : {issue}|Un signalement « {issue} » dans {product} est marqué comme résolu. La mise à jour figure dans le récapitulatif du jour.
it|R: {issue}|L'assistenza sta verificando «{issue}» in {product}. Il team sta esaminando le segnalazioni più recenti.|R: {issue}|Una segnalazione di «{issue}» in {product} risulta risolta. L'aggiornamento compare nel riepilogo di oggi.

same_status_word unrelated
en|We closed your request|The request to update the billing address in {product} is complete. Ticket {r1}.|We closed your request|We've sent the replacement power adapter for asset {asset}. Ticket {x2}.
de|Anfrage abgeschlossen|Die Rechnungsadresse in {product} wurde geändert. Ticket {r1}.|Anfrage abgeschlossen|Das Ersatznetzteil für Gerät {asset} wurde verschickt. Ticket {x2}.
fr|Votre demande est close|L'adresse de facturation de {product} a été mise à jour. Dossier {r1}.|Votre demande est close|Le bloc d'alimentation de remplacement pour l'appareil {asset} a été expédié. Dossier {x2}.
it|Richiesta chiusa|L'indirizzo di fatturazione in {product} è stato aggiornato. Pratica {r1}.|Richiesta chiusa|Abbiamo spedito l'alimentatore sostitutivo per il dispositivo {asset}. Pratica {x2}.

shared_product unrelated
en|{product}: help with an invoice|The finance desk confirmed where to download the tax invoice. Case {r1}.|{product}: language setting|The display language request goes to the accessibility desk. Case {x2}.
de|{product}: Hilfe zur Rechnung|Die Buchhaltung hat bestätigt, wo die Steuerrechnung heruntergeladen werden kann. Ticket {r1}.|{product}: Spracheinstellung|Die Anfrage zur Anzeigesprache geht an das Team für Barrierefreiheit. Ticket {x2}.
fr|{product} : aide concernant une facture|Le service comptable a indiqué où télécharger la facture fiscale. Dossier {r1}.|{product} : langue d'affichage|La demande sur la langue d'affichage est transmise au service accessibilité. Dossier {x2}.
it|{product}: assistenza per una fattura|La contabilità ha indicato dove scaricare la fattura fiscale. Pratica {r1}.|{product}: lingua di visualizzazione|La richiesta sulla lingua di visualizzazione passa al team accessibilità. Pratica {x2}.
"""


TOPICS = (
    ("planning check-in", "Wochenplanung", "point de planification", "incontro di pianificazione"),
    ("demo rehearsal", "Demoprobe", "répétition de la démo", "prova della demo"),
    ("workshop debrief", "Workshop-Nachbesprechung", "bilan de l'atelier", "bilancio del laboratorio"),
    ("design review", "Designbesprechung", "revue de conception", "revisione del progetto"),
    ("project clinic", "Projektsprechstunde", "permanence projet", "sportello progetti"),
    ("handover check-in", "Übergabebesprechung", "point de passation", "incontro di passaggio consegne"),
    ("release prep", "Release-Vorbereitung", "préparation de la mise en ligne", "preparazione del rilascio"),
    ("open office hours", "Offene Sprechstunde", "permanence ouverte", "sportello aperto"),
    ("accessibility review", "Barrierefreiheitsprüfung", "revue d'accessibilité", "verifica di accessibilità"),
    ("portfolio sync", "Portfolioabgleich", "point sur le portefeuille projets", "allineamento sui progetti"),
)

# Synthetic services and flight numbers use real airport codes for leg comparisons.
PRODUCTS = ("Field Desk", "Relay Board", "Counter Log", "Daybook Test", "Room Ledger", "Route Desk")
ROUTES = (
    ("ZRH", "VIE", "KRK"), ("GVA", "AMS", "BGO"), ("BSL", "FRA", "GOT"),
    ("MUC", "CPH", "TLL"), ("BRU", "HEL", "VNO"), ("ORY", "LYS", "TLS"),
    ("LIN", "FCO", "CTA"), ("MXP", "MAD", "OPO"), ("BOD", "AMS", "HAM"),
    ("STR", "ZRH", "LJU"), ("CDG", "OSL", "TRD"), ("VCE", "VIE", "PRG"),
)

ISSUES = (
    ("Blank export", "Leerer Export", "Export vide", "Esportazione vuota"),
    ("Duplicate alerts", "Doppelte Meldungen", "Alertes en double", "Avvisi duplicati"),
    ("Slow search", "Langsame Suche", "Recherche lente", "Ricerca lenta"),
    ("Missing tags", "Fehlende Schlagwörter", "Étiquettes manquantes", "Etichette mancanti"),
    ("Frozen dashboard", "Eingefrorene Übersicht", "Tableau de bord bloqué", "Cruscotto bloccato"),
    ("Delayed sync", "Verzögerter Abgleich", "Synchronisation en retard", "Sincronizzazione in ritardo"),
    ("Missing status history", "Fehlender Statusverlauf", "Historique des statuts manquant", "Cronologia degli stati mancante"),
    ("Stalled upload", "Upload hängt", "Téléversement bloqué", "Caricamento bloccato"),
)

QUEUES = (
    ("Account Support", "Kontoservice", "Gestion des comptes", "Gestione account"),
    ("Technical Support", "Technischer Support", "Assistance technique", "Assistenza tecnica"),
    ("Billing", "Abrechnung", "Facturation", "Fatturazione"),
    ("Data Services", "Datendienste", "Services de données", "Servizi dati"),
)

EXPORT_ANSWERS = (
    (
        "workspace admins can save an export from the project list",
        "Admins können in der Projektliste einen Export speichern",
        "les administrateurs peuvent enregistrer un export depuis la liste des projets",
        "chi amministra lo spazio può salvare un'esportazione dall'elenco dei progetti",
    ),
    (
        "editors can download a CSV from the report menu",
        "Personen mit Bearbeitungsrechten können im Berichtsmenü eine CSV-Datei herunterladen",
        "les titulaires du droit de modification peuvent télécharger un CSV depuis le menu du rapport",
        "chi ha il permesso di modifica può scaricare un CSV dal menu del rapporto",
    ),
    (
        "monthly reports are available under Exports after the first day of the month",
        "Monatsberichte stehen ab dem zweiten Tag des Monats unter Exporte bereit",
        "les rapports mensuels sont disponibles sous Exports dès le deuxième jour du mois",
        "i rapporti mensili si trovano in Esportazioni a partire dal secondo giorno del mese",
    ),
    (
        "scheduled downloads appear under Downloads for 48 hours",
        "geplante Downloads sind 48 Stunden lang unter Downloads verfügbar",
        "les téléchargements programmés restent disponibles 48 heures dans Téléchargements",
        "i download programmati restano disponibili nella sezione Download per 48 ore",
    ),
    (
        "you can download reports one at a time from their detail pages",
        "Berichte können einzeln über ihre Detailseiten heruntergeladen werden",
        "vous pouvez télécharger les rapports un par un depuis leur fiche",
        "puoi scaricare i rapporti uno alla volta dalle rispettive pagine di dettaglio",
    ),
)

AGENDA_ITEMS = (
    (
        "the questions collected this week",
        "die Fragen dieser Woche",
        "les questions recueillies cette semaine",
        "le domande raccolte questa settimana",
    ),
    (
        "the list of open decisions",
        "die Liste der offenen Entscheidungen",
        "la liste des décisions en suspens",
        "l'elenco delle decisioni in sospeso",
    ),
    (
        "the proposed order of presentations",
        "die vorgeschlagene Reihenfolge der Präsentationen",
        "l'ordre proposé pour les présentations",
        "l'ordine proposto per gli interventi",
    ),
    (
        "the notes from the last two sessions",
        "die Notizen der letzten beiden Sitzungen",
        "les notes des deux dernières séances",
        "gli appunti degli ultimi due incontri",
    ),
)

COMMENTS = (
    (
        "Could someone bring the last set of notes?",
        "Kann jemand das letzte Protokoll mitbringen?",
        "Quelqu'un peut-il apporter le dernier compte rendu ?",
        "Qualcuno può portare l'ultimo verbale?",
    ),
    (
        "Can we leave ten minutes for questions at the end?",
        "Können wir am Ende zehn Minuten für Fragen lassen?",
        "Peut-on garder dix minutes pour les questions à la fin ?",
        "Possiamo lasciare dieci minuti per le domande alla fine?",
    ),
    (
        "Who has the updated list of attendees?",
        "Wer hat die aktuelle Teilnehmerliste?",
        "Qui a la liste à jour des participants ?",
        "Chi ha l'elenco aggiornato dei partecipanti?",
    ),
    (
        "I'll bring an HDMI adapter if we need one.",
        "Ich bringe einen HDMI-Adapter mit, falls wir einen brauchen.",
        "J'apporterai un adaptateur HDMI au cas où.",
        "Porterò un adattatore HDMI, se serve.",
    ),
    (
        "Can you send the floor plan before the meeting?",
        "Könnt ihr den Raumplan vor dem Treffen schicken?",
        "Pouvez-vous envoyer le plan de la salle avant la réunion ?",
        "Potete mandare la pianta della sala prima della riunione?",
    ),
)

MONTHS = {
    "en": "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(),
    "de": "Jan. Feb. März Apr. Mai Juni Juli Aug. Sept. Okt. Nov. Dez.".split(),
    "fr": "janv. févr. mars avr. mai juin juil. août sept. oct. nov. déc.".split(),
    "it": "gen feb mar apr mag giu lug ago set ott nov dic".split(),
}


def format_date(day, lang, style):
    if style == 0:
        return day.isoformat()
    if style == 1:
        formats = {
            "en": f"{day.day:02d}/{day.month:02d}/{day.year}",
            "de": f"{day.day:02d}.{day.month:02d}.{day.year}",
            "fr": f"{day.day:02d}/{day.month:02d}/{day.year}",
            "it": f"{day.day:02d}/{day.month:02d}/{day.year}",
        }
        return formats[lang]
    month = MONTHS[lang][day.month - 1]
    if lang == "en":
        return f"{month} {day.day}, {day.year}"
    day_suffix = "." if lang == "de" else ""
    return f"{day.day}{day_suffix} {month} {day.year}"


def format_time(minutes, lang, style):
    hours, mins = divmod(minutes, 60)
    if lang == "en" and style == 1:
        return f"{hours % 12 or 12}:{mins:02d} {'a.m.' if hours < 12 else 'p.m.'}"
    if lang == "fr" and style == 2:
        return f"{hours} h {mins:02d}"
    return f"{hours:02d}:{mins:02d}"


def format_reference(token, style):
    match style:
        case 0:
            return token
        case 1:
            return token.lower()
        case 2:
            return f"{token[:3]}-{token[3:]}"
        case 3:
            return f"#{token}"
        case 4:
            return f"{token[:3]} {token[3:]}"


def context(rng, lang, scenario, sample, product_issue):
    lang_index = LANGUAGES.index(lang)
    day = date(2027, 1, 8) + timedelta(days=rng.randrange(650))
    if scenario.family == "calendar_occurrence_move" and day.weekday() > 3:
        day -= timedelta(days=day.weekday() - 3)
    date_style = rng.randrange(3)
    base_time = rng.randrange(7 * 4, 13 * 4) * 15
    time_style = rng.randrange(3)
    change = rng.choice((15, 30, 45, 60, 90, 120))
    new_time = base_time + rng.choice((-change, change)) if scenario.domain == "calendar" else base_time + change
    connection = max(base_time, new_time) + rng.choice((195, 225, 255, 285))

    token = "".join(rng.choices("23456789ACDEFHJKMNPQRTUVWXYZ", k=6))
    if sample % 3 == 0:
        last = rng.choice("23456789".replace(token[-1], ""))
        other = token[:-1] + last
    else:
        other = f"{rng.choice('CFRS')}{rng.randrange(10000, 100000)}"
    reference_styles = rng.sample(range(5), 2) if sample % 4 != 0 else (0, 0)
    first_style, second_style = reference_styles
    o, dest, end = rng.choice(ROUTES)
    carrier = rng.choice(("XQA", "VNU", "QVS", "ZKE", "YKT"))
    number, next_number = rng.sample(range(120, 980), 2)
    flight_styles = rng.sample(("{} {}", "{}{}", "{}-{}"), 2)
    room, room2 = rng.sample(("A12", "B06", "C24", "D03", "Orion", "Linde", "Opal", "Jura"), 2)
    wing = rng.choice("ABCD")
    first_gate, second_gate = rng.sample(range(2, 48), 2)
    terminal, terminal2 = rng.sample(("1", "2", "3"), 2)
    belt, belt2 = rng.sample(range(1, 13), 2)
    product, issue = product_issue
    product2 = rng.choice(tuple(name for name in PRODUCTS if name != product))
    queue, queue2 = rng.sample(QUEUES, 2)
    days, days2 = rng.sample((7, 14, 21, 30, 45, 60, 90, 120), 2)
    unit, unit2 = rng.sample(("N01", "N02", "S04", "E11", "E14", "W08"), 2)
    amount = rng.choice((16, 19, 23, 32, 38, 42, 48, 55, 64, 71, 84, 108, 142))
    cents = rng.choice((0, 20, 50, 90))

    def date_text(value):
        return format_date(value, lang, date_style)

    def time_text(value):
        return format_time(value, lang, time_style)

    return {
        "topic": rng.choice(TOPICS)[lang_index],
        "room": room,
        "room2": room2,
        "comment": COMMENTS[sample % len(COMMENTS)][lang_index],
        "agenda_item": AGENDA_ITEMS[(sample // 2) % len(AGENDA_ITEMS)][lang_index],
        "d": date_text(day),
        "d2": date_text(day + timedelta(days=rng.choice((1, 2, 3)))),
        "week": date_text(day + timedelta(days=7)),
        "earlier": date_text(day - timedelta(days=rng.randint(2, 6))),
        "far": date_text(day + timedelta(weeks=rng.randint(5, 11))),
        "time": time_text(base_time),
        "time2": time_text(new_time),
        "connection": time_text(connection),
        "r1": format_reference(token, first_style),
        "r2": format_reference(token, second_style),
        "x1": format_reference(other, first_style),
        "x2": format_reference(other, second_style),
        "o": o,
        "dest": dest,
        "end": end,
        "f1": flight_styles[0].format(carrier, number),
        "f2": flight_styles[1].format(carrier, number),
        "next_f": f"{carrier} {next_number}",
        "gate": f"{wing}{first_gate}",
        "gate2": f"{wing if sample % 3 else rng.choice('ABCD')}{second_gate}",
        "terminal": terminal,
        "terminal2": terminal2,
        "belt": belt,
        "belt2": belt2,
        "seat": f"{rng.randint(6, 34)}{rng.choice('ABCDEF')}",
        "ticket": f"970-{rng.randrange(10**9, 10**10)}",
        "price": f"EUR {amount}.{cents:02d}" if lang == "en" else f"{amount},{cents:02d} EUR",
        "product": product,
        "product2": product2,
        "queue": queue[lang_index],
        "queue2": queue2[lang_index],
        "issue": issue[lang_index],
        "asset": f"LAB-{rng.randrange(100, 850)}",
        "days": days,
        "days2": days2,
        "unit": unit,
        "unit2": unit2,
        "export_answer": EXPORT_ANSWERS[sample % len(EXPORT_ANSWERS)][lang_index],
    }


def comparison(scenario, lang, sample, rng, product_issue):
    fields = context(rng, lang, scenario, sample, product_issue)
    a_subject, a_preview, b_subject, b_preview = (
        template.format_map(fields) for template in scenario.messages[lang]
    )
    gaps = (2, 5, 13, 27, 46, 60, 95)
    if scenario.family not in AIRPORT_STATUS_FAMILIES:
        gaps += (175, 360, 720, 1440, 2880)
    gap = rng.choice(gaps)
    first_sent = rng.choice((0, 0, 0, 3, 9, 40))
    second_sent = first_sent + gap
    second_received = second_sent + rng.choice((0, 1, 2, 7, 19, 65))
    reversed_delivery = sample % 5 in (1, 3)
    if reversed_delivery:
        delays = (1, 4, 12, 33, 89)
        if scenario.family not in AIRPORT_STATUS_FAMILIES:
            delays += (310, 930)
        first_received = second_received + rng.choice(delays)
    else:
        first_received = min(first_sent + rng.choice((0, 1, 7, 23, 95)), second_received - 1)
    earlier = {
        "subject": a_subject[0].upper() + a_subject[1:], "preview": a_preview,
        "sent": first_sent, "received": first_received,
    }
    later = {
        "subject": b_subject[0].upper() + b_subject[1:], "preview": b_preview,
        "sent": second_sent, "received": second_received,
    }
    if scenario.relation == "replace":
        label = "a_replaces_b" if reversed_delivery else "b_replaces_a"
    else:
        label = "unrelated" if scenario.relation == "unrelated" else "keep_both"
    a, b = (later, earlier) if reversed_delivery else (earlier, later)
    return {
        "family": scenario.family, "domain": scenario.domain, "lang": lang, "a": a, "b": b,
        "label": label,
    }


def catalog():
    return {
        scenario.family: scenario
        for domain, source in zip(DOMAINS, (CALENDAR, FLIGHTS, SUPPORT), strict=True)
        for scenario in scenarios(domain, source)
    }


def generate():
    rng = random.Random(SEED)
    product_issues = [(product, issue) for product in PRODUCTS for issue in ISSUES]
    rows = []
    for scenario in catalog().values():
        for lang in LANGUAGES:
            variants = rng.sample(product_issues, SAMPLES_PER_LANGUAGE)
            rows.extend(
                comparison(scenario, lang, sample, rng, product_issue)
                for sample, product_issue in enumerate(variants)
            )
    rng.shuffle(rows)
    for number, row in enumerate(rows, start=1):
        yield {"id": f"travel-{number:06d}", **row}


def validate(rows):
    expected_keys = {"id", "family", "domain", "lang", "a", "b", "label"}
    expected_message_keys = {"subject", "preview", "sent", "received"}
    families = catalog()
    coverage = Counter()
    ids = set()
    text_pairs = set()
    for row in rows:
        if set(row) != expected_keys or row["lang"] not in LANGUAGES or row["domain"] not in DOMAINS:
            raise ValueError(f"Invalid row fields: {row}")
        scenario = families.get(row["family"])
        if scenario is None or scenario.domain != row["domain"]:
            raise ValueError(f"Invalid domain or family: {row['id']}")
        identifier = row["id"]
        if not re.fullmatch(r"travel-[0-9]{6}", identifier) or identifier in ids:
            raise ValueError(f"Invalid or duplicate ID: {identifier}")
        ids.add(identifier)
        for message in (row["a"], row["b"]):
            if set(message) != expected_message_keys:
                raise ValueError(f"Invalid message fields: {identifier}")
            if any(
                not isinstance(message[key], str) or not message[key].strip() or
                any(char in message[key] for char in "\r\n{}")
                for key in ("subject", "preview")
            ):
                raise ValueError(f"Invalid subject or preview: {identifier}")
            if any(type(message[key]) is not int for key in ("sent", "received")):
                raise ValueError(f"Invalid timestamp type: {identifier}")
            if not 0 <= message["sent"] <= message["received"]:
                raise ValueError(f"Invalid message timestamps: {identifier}")
        a, b = row["a"], row["b"]
        if a["received"] >= b["received"] or a["sent"] == b["sent"]:
            raise ValueError(f"Invalid delivery order: {identifier}")
        reversed_delivery = a["sent"] > b["sent"]
        match scenario.relation:
            case "replace":
                expected_label = "a_replaces_b" if reversed_delivery else "b_replaces_a"
            case "keep":
                expected_label = "keep_both"
            case "unrelated":
                expected_label = "unrelated"
        if row["label"] != expected_label:
            raise ValueError(f"Invalid comparison label: {identifier}")
        pair = tuple(sorted((message["subject"], message["preview"]) for message in (a, b)))
        if pair[0] == pair[1] or pair in text_pairs:
            raise ValueError(f"Duplicate message pair: {identifier}")
        text_pairs.add(pair)
        coverage[row["family"], row["lang"], reversed_delivery] += 1

    for family in families:
        for lang in LANGUAGES:
            for reverse, count in ((False, 12), (True, 8)):
                if coverage.pop((family, lang, reverse), 0) != count:
                    raise ValueError(f"Incomplete coverage: {family} {lang} reverse={reverse}")
    if coverage:
        raise ValueError(f"Unexpected coverage: {coverage}")
