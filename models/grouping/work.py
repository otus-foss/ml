"""Generate the synthetic work comparison pairs."""

import random
import re
from collections import Counter
from dataclasses import dataclass


SEED = 746329
LANGUAGES = ("en", "de", "fr", "it")
DOMAINS = ("github", "documents", "jobs")
EXAMPLES_PER_CASE = 24


@dataclass(frozen=True)
class Case:
    domain: str
    family: str
    outcome: str
    identity: str
    messages: dict[str, tuple[str, str, str, str]]


def translated_messages(translations):
    messages = {}
    for line in translations.strip().splitlines():
        lang, subject_a, preview_a, subject_b, preview_b = line.strip().split("|")
        if lang in messages:
            raise ValueError(f"Repeated translation: {lang}")
        messages[lang] = (subject_a, preview_a, subject_b, preview_b)
    if tuple(messages) != LANGUAGES:
        raise ValueError("Missing or misordered translations")
    return messages


def case(domain, family, outcome, identity, translations):
    return Case(domain, family, outcome, identity, translated_messages(translations))


CASES = [
    case("github", "check_rerun", "replace", "same", """
en|{topic}: {check} failed|Attempt {number} on {revision} ended with an infrastructure timeout. An automatic retry is queued. {ref}|{check} passed on retry|Attempt {next_number} on {revision} passed. GitHub now shows a green check for {topic}. {other}
de|{topic}: {check} fehlgeschlagen|Versuch {number} für {revision} ist wegen eines Runner-Timeouts fehlgeschlagen. Ein neuer Versuch startet automatisch. {ref}|{check} beim erneuten Lauf erfolgreich|Versuch {next_number} für {revision} war erfolgreich. Für {topic} ist der Check jetzt grün. {other}
fr|{topic} : échec de {check}|Tentative {number} sur {revision} interrompue par un délai dépassé côté runner. Relance automatique prévue. {ref}|{check} a réussi après relance|La tentative {next_number} sur {revision} est passée. Le contrôle de {topic} est au vert. {other}
it|{topic}: {check} non riuscito|Il tentativo {number} su {revision} è scaduto sul runner. È previsto un nuovo tentativo automatico. {ref}|{check} superato al nuovo tentativo|Il tentativo {next_number} su {revision} è riuscito. Il controllo per {topic} ora è verde. {other}
"""),
    case("github", "run_progress", "replace", "same", """
en|{check} is queued|The run for {topic} at {revision} is waiting for a runner. Run {run}. {ref}|{topic}: runner assigned|Run {run} has started on {revision}. Its current status is in progress. {other}
de|{check} wartet auf einen Runner|Der Lauf für {topic} auf {revision} steht in der Warteschlange. Lauf {run}. {ref}|{topic}: Runner zugewiesen|Lauf {run} für {revision} wurde gestartet und läuft jetzt. {other}
fr|{check} en file d'attente|L'exécution sur {revision} attend un runner. Pull request : "{topic}". Exécution {run}. {ref}|{topic} : runner attribué|L'exécution {run} a démarré sur {revision}. Elle est en cours. {other}
it|{check} in coda|L'esecuzione per {topic} su {revision} attende un runner. Numero {run}. {ref}|{topic}: runner assegnato|L'esecuzione {run} su {revision} è iniziata ed è ancora in corso. {other}
"""),
    case("github", "merge_queue", "replace", "same", """
en|Queue position for {topic}|The pull request is at position {position} in the {branch} merge queue. {ref}|Moved up the merge queue: {topic}|The pull request is now at position {nearer} in the {branch} merge queue. {other}
de|Warteschlangenplatz für {topic}|Der Pull Request steht in der Merge-Warteschlange für {branch} auf Platz {position}. {ref}|In der Warteschlange vorgerückt: {topic}|Aktueller Platz in der Merge-Warteschlange für {branch}: {nearer}. {other}
fr|Position de {topic} dans la file|La pull request est en position {position} dans la file de fusion vers {branch}. {ref}|Progression dans la file de fusion : {topic}|La pull request est maintenant en position {nearer} pour la fusion vers {branch}. {other}
it|Posizione in coda di {topic}|La pull request occupa la posizione {position} nella coda di merge di {branch}. {ref}|Nuova posizione in coda di merge: {topic}|La pull request è ora in posizione {nearer} nella coda di {branch}. {other}
"""),
    case("github", "branch_comparison", "replace", "same", """
en|Branch comparison for {topic}|At the last sync, the head branch was {number} commits behind {branch}. {ref}|Branch comparison refreshed|The head branch for {topic} is now even with {branch}. {other}
de|Branch-Vergleich für {topic}|Beim letzten Abgleich lag der Quellbranch {number} Commits hinter {branch}. {ref}|Neuer Stand des Branch-Vergleichs|Der Quellbranch für {topic} ist jetzt auf demselben Stand wie {branch}. {other}
fr|Comparaison des branches pour {topic}|Au dernier relevé, la branche source avait {number} commits de retard sur {branch}. {ref}|Comparaison des branches actualisée|La branche source de {topic} est maintenant au même niveau que {branch}. {other}
it|Confronto dei branch per {topic}|All'ultimo controllo il branch di origine era indietro di {number} commit rispetto a {branch}. {ref}|Confronto dei branch aggiornato|Il branch di origine per {topic} ora è allineato con {branch}. {other}
"""),
    case("github", "review_status", "replace", "same", """
en|Ready for review: {topic}|The pull request has moved out of draft. Current state: ready for review. {ref}|Back in draft: {topic}|Current pull request state: draft. {other}
de|Bereit zur Prüfung: {topic}|Der Pull Request ist kein Entwurf mehr und steht zur Prüfung bereit. {ref}|Wieder im Entwurf: {topic}|Der Pull Request wurde zurück in den Entwurfsstatus gesetzt. {other}
fr|Prêt pour la revue : {topic}|La pull request a quitté le mode brouillon. Elle est prête pour la revue. {ref}|De retour en brouillon : {topic}|État actuel de la pull request : brouillon. {other}
it|Pronto per la revisione: {topic}|La pull request è uscita dallo stato di bozza ed è pronta per la revisione. {ref}|Di nuovo in bozza: {topic}|Stato attuale della pull request: bozza. {other}
"""),
    case("github", "independent_review_comments", "keep_both", "same", """
en|New review comment on {topic}|At {file}:{line}: {task_a} {ref}|New review comment on {topic}|At {other_file}:{other_line}: {task_b} {other}
de|Neuer Review-Kommentar zu {topic}|In {file}, Zeile {line}: {task_a} {ref}|Neuer Review-Kommentar zu {topic}|In {other_file}, Zeile {other_line}: {task_b} {other}
fr|Nouveau commentaire de revue sur {topic}|Dans {file}, ligne {line} : {task_a} {ref}|Nouveau commentaire de revue sur {topic}|Dans {other_file}, ligne {other_line} : {task_b} {other}
it|Nuovo commento di revisione su {topic}|In {file}, riga {line}: {task_a} {ref}|Nuovo commento di revisione su {topic}|In {other_file}, riga {other_line}: {task_b} {other}
"""),
    case("github", "review_required_checks_passed", "keep_both", "same", """
en|Review requested for {topic}|Code owners need your approval before this can merge into {branch}. {ref}|{topic}: all checks passed|The required checks on {revision} passed. Code owner approval is still pending. {other}
de|Review für {topic} angefordert|Vor dem Merge nach {branch} brauchen die Code Owners deine Freigabe. {ref}|{topic}: alle Checks erfolgreich|Alle erforderlichen Checks für {revision} waren erfolgreich. Die Freigabe der Code Owners fehlt noch. {other}
fr|Revue demandée pour {topic}|Ton approbation est requise avant la fusion vers {branch}. {ref}|{topic} : contrôles au vert|Les contrôles requis sur {revision} sont passés. L'approbation reste à faire. {other}
it|Revisione richiesta per {topic}|Serve la tua approvazione prima del merge in {branch}. {ref}|{topic}: tutti i controlli superati|I controlli obbligatori su {revision} sono passati. Manca ancora l'approvazione dei code owner. {other}
"""),
    case("github", "parallel_checks", "keep_both", "same", """
en|{topic}: {check} failed|Run {run} for {revision} finished with a failing {check} job. {ref}|{topic}: {other_check} passed|Run {run} for {revision} finished the {other_check} job successfully. {other}
de|{topic}: {check} fehlgeschlagen|In Lauf {run} für {revision} ist der Job {check} fehlgeschlagen. {ref}|{topic}: {other_check} erfolgreich|In Lauf {run} für {revision} ist der Job {other_check} durchgelaufen. {other}
fr|{topic} : échec de {check}|Dans l'exécution {run} sur {revision}, le job {check} a échoué. {ref}|{topic} : {other_check} réussi|Dans l'exécution {run} sur {revision}, le job {other_check} a réussi. {other}
it|{topic}: {check} non riuscito|Nell'esecuzione {run} su {revision} è fallito il job {check}. {ref}|{topic}: {other_check} superato|Il job {other_check} dell'esecuzione {run} su {revision} è riuscito. {other}
"""),
    case("github", "deployment_receipt", "keep_both", "same", """
en|Deployment record for {topic}|Keep receipt DEP-{run} for the deployment of {revision} to {environment}. It includes the deployment log. {ref}|{environment} status for {topic}|The current health check for {revision} is green. {other}
de|Nachweis für das Deployment von {topic}|Beleg DEP-{run} dokumentiert das Deployment von {revision} nach {environment} und enthält das Protokoll. {ref}|Status von {topic} in {environment}|Der aktuelle Healthcheck für {revision} ist grün. {other}
fr|Justificatif de déploiement pour {topic}|Le reçu DEP-{run} contient le journal du déploiement de {revision} vers {environment}. {ref}|État de {topic} dans {environment}|Le contrôle de santé actuel de {revision} est au vert. {other}
it|Ricevuta di distribuzione per {topic}|La ricevuta DEP-{run} contiene il log della distribuzione di {revision} in {environment}. {ref}|Stato di {topic} in {environment}|Il controllo di integrità di {revision} è verde. {other}
"""),
    case("github", "same_number_different_repository", "unrelated", "split", """
en|{topic}: in the merge queue|Position {position} for {branch}. {ref}|{topic}: in the merge queue|Position {nearer} for {branch}. {other}
de|{topic} in der Merge-Warteschlange|Platz {position} für {branch}. {ref}|{topic} in der Merge-Warteschlange|Platz {nearer} für {branch}. {other}
fr|{topic} dans la file de fusion|Position {position} pour {branch}. {ref}|{topic} dans la file de fusion|Position {nearer} pour {branch}. {other}
it|{topic} nella coda di merge|Posizione {position} per {branch}. {ref}|{topic} nella coda di merge|Posizione {nearer} per {branch}. {other}
"""),
    case("github", "same_title_different_pull_request", "unrelated", "other", """
en|{topic}: checks pending|Waiting for {check} before this pull request can merge into {branch}. {ref}|{topic}: checks passed|The {check} check passed for this pull request targeting {branch}. {other}
de|{topic}: Checks stehen aus|Vor dem Merge nach {branch} wartet dieser Pull Request auf {check}. {ref}|{topic}: Checks erfolgreich|Der Check {check} für diesen Pull Request nach {branch} war erfolgreich. {other}
fr|{topic} : contrôles en attente|Cette pull request attend {check} avant de rejoindre {branch}. {ref}|{topic} : contrôles réussis|Le contrôle {check} a réussi pour cette pull request vers {branch}. {other}
it|{topic}: controlli in attesa|Questa pull request attende {check} prima del merge in {branch}. {ref}|{topic}: controlli superati|Il controllo {check} è passato per questa pull request verso {branch}. {other}
"""),
    case("github", "missing_pull_request_reference", "keep_both", "ambiguous", """
en|{check} is queued|Waiting for a runner in {scope}. Workflow branch: {branch}.|{check} has started|A runner picked up a {check} job in {scope}. The {branch} workflow is in progress.
de|{check} steht in der Warteschlange|In {scope} wartet ein Lauf auf einen Runner. Das ist die Übersicht für den Workflow auf {branch}.|{check} gestartet|Ein Runner hat in {scope} einen Job für {check} übernommen. Der Workflow auf {branch} läuft.
fr|{check} en file d'attente|Un job attend un runner dans {scope}. C'est le récapitulatif du workflow sur {branch}.|{check} a démarré|Un runner a démarré un job {check} dans {scope}. Le workflow sur {branch} est en cours.
it|{check} in coda|Un job attende un runner in {scope}. È il riepilogo del workflow su {branch}.|{check} è partito|Un runner ha avviato un job {check} in {scope}. Il workflow su {branch} è in corso.
"""),
    case("documents", "export_progress", "replace", "same", """
en|Export queued: {topic}|Your PDF export request EXP-{run} is in the queue. {ref}|Export ready: {topic}|Request EXP-{run} finished. The PDF is ready under Exports. {other}
de|Export in der Warteschlange: {topic}|Dein PDF-Export EXP-{run} wartet auf die Verarbeitung. {ref}|Export fertig: {topic}|Der Auftrag EXP-{run} ist abgeschlossen. Die PDF-Datei liegt unter Exporte. {other}
fr|Export en attente : {topic}|Ta demande d'export PDF EXP-{run} est dans la file. {ref}|Export prêt : {topic}|La demande EXP-{run} est terminée. Le PDF est disponible dans Exports. {other}
it|Esportazione in coda: {topic}|La richiesta di esportazione PDF EXP-{run} è in attesa. {ref}|Esportazione pronta: {topic}|La richiesta EXP-{run} è completata. Il PDF è disponibile in Esportazioni. {other}
"""),
    case("documents", "review_window", "replace", "same", """
en|Read-only review window for {topic}|The scheduled read-only window starts at {time_a} UTC on {day}. {ref}|New start for read-only review: {topic}|The same read-only window on {day} now starts at {time_b} UTC. {other}
de|Zeitfenster mit Lesezugriff für {topic}|Am {day} beginnt der Lesezugriff um {time_a} UTC. {ref}|Neuer Beginn für den Lesezugriff: {topic}|Das Zeitfenster am {day} beginnt jetzt um {time_b} UTC. {other}
fr|Créneau de revue en lecture seule pour {topic}|Le créneau du {day} ouvre à {time_a} UTC. {ref}|Nouvel horaire de consultation : {topic}|Le même créneau en lecture seule du {day} ouvre désormais à {time_b} UTC. {other}
it|Finestra di revisione in sola lettura per {topic}|La sola lettura comincia il {day} alle {time_a} UTC. {ref}|Nuovo orario di apertura: {topic}|La stessa finestra in sola lettura del {day} comincia ora alle {time_b} UTC. {other}
"""),
    case("documents", "sync_progress", "replace", "same", """
en|{topic} is syncing|Sync {run} is waiting for the latest edits to reach the workspace. {ref}|{topic} is up to date|Sync {run} finished. The workspace now shows the latest edits. {other}
de|{topic} wird synchronisiert|Auftrag {run} überträgt noch die letzten Änderungen in den Arbeitsbereich. {ref}|{topic} ist aktuell|Auftrag {run} ist fertig. Im Arbeitsbereich sind jetzt die letzten Änderungen zu sehen. {other}
fr|Synchronisation de {topic} en cours|La synchronisation {run} transmet les dernières modifications à l'espace de travail. {ref}|{topic} est à jour|La synchronisation {run} est terminée. Les dernières modifications sont visibles dans l'espace. {other}
it|Sincronizzazione di {topic} in corso|La sincronizzazione {run} sta riportando le ultime modifiche nello spazio di lavoro. {ref}|{topic} è aggiornato|La sincronizzazione {run} è terminata. Le ultime modifiche sono visibili nello spazio di lavoro. {other}
"""),
    case("documents", "retention_expiry", "replace", "same", """
en|Scheduled cleanup for {topic}|The current automatic cleanup time is {time_a} UTC on {day}. {ref}|Cleanup rescheduled for {topic}|Automatic cleanup is now scheduled for {time_b} UTC on {day}. {other}
de|Geplante Bereinigung für {topic}|Die automatische Bereinigung ist für den {day}, {time_a} UTC, geplant. {ref}|Bereinigung für {topic} verschoben|Die automatische Bereinigung läuft am {day} jetzt um {time_b} UTC. {other}
fr|Nettoyage programmé pour {topic}|Le nettoyage automatique est prévu le {day} à {time_a} UTC. {ref}|Nouvel horaire de nettoyage pour {topic}|Le nettoyage automatique aura lieu le {day} à {time_b} UTC. {other}
it|Pulizia programmata per {topic}|La pulizia automatica è prevista il {day} alle {time_a} UTC. {ref}|Nuovo orario di pulizia per {topic}|La pulizia automatica è stata spostata al {day}, alle {time_b} UTC. {other}
"""),
    case("documents", "search_index_status", "replace", "same", """
en|{topic} is being indexed|The search index is processing update {run}. Recent edits may not show in search yet. {ref}|Search index updated for {topic}|Update {run} is in the index. Search now shows the current version. {other}
de|{topic} wird für die Suche erfasst|Der Suchindex verarbeitet Update {run}. Die letzten Änderungen erscheinen eventuell noch nicht in der Suche. {ref}|Suchindex für {topic} aktualisiert|Update {run} ist im Index. Die Suche zeigt den aktuellen Stand. {other}
fr|Indexation de {topic} en cours|Le moteur traite la mise à jour {run}. Les dernières modifications peuvent manquer dans la recherche. {ref}|Index de {topic} à jour|La mise à jour {run} figure dans l'index. La recherche affiche la version actuelle. {other}
it|Indicizzazione di {topic} in corso|L'indice sta elaborando l'aggiornamento {run}. Le ultime modifiche potrebbero non comparire nella ricerca. {ref}|Indice aggiornato per {topic}|L'aggiornamento {run} è nell'indice. La ricerca mostra la versione corrente. {other}
"""),
    case("documents", "comments_in_different_sections", "keep_both", "same", """
en|New comment in {topic}|Comment on page {number}: {task_a} {ref}|New comment in {topic}|Comment on page {next_number}: {task_b} {other}
de|Neuer Kommentar in {topic}|Kommentar auf Seite {number}: {task_a} {ref}|Neuer Kommentar in {topic}|Kommentar auf Seite {next_number}: {task_b} {other}
fr|Nouveau commentaire dans {topic}|Commentaire à la page {number} : {task_a} {ref}|Nouveau commentaire dans {topic}|Commentaire à la page {next_number} : {task_b} {other}
it|Nuovo commento in {topic}|Commento a pagina {number}: {task_a} {ref}|Nuovo commento in {topic}|Commento a pagina {next_number}: {task_b} {other}
"""),
    case("documents", "signature_still_due", "keep_both", "same", """
en|Your signature is due for {topic}|Please sign packet SIG-{run} by {day} at {time_a} UTC. The request is waiting on you. {ref}|{topic} was updated|A note was added to the workspace copy. Packet SIG-{run} still needs your signature. {other}
de|Deine Unterschrift für {topic} fehlt|Bitte unterschreibe das Paket SIG-{run} bis zum {day}, {time_a} UTC. {ref}|{topic} wurde aktualisiert|Die Kopie im Arbeitsbereich hat eine neue Notiz. Das Paket SIG-{run} wartet weiter auf deine Unterschrift. {other}
fr|Signature attendue pour {topic}|Merci de signer le dossier SIG-{run} avant le {day} à {time_a} UTC. {ref}|{topic} a été mis à jour|Une note a été ajoutée à la copie de travail. Le dossier SIG-{run} attend toujours ta signature. {other}
it|Firma richiesta per {topic}|Firma il fascicolo SIG-{run} entro il {day} alle {time_a} UTC. {ref}|{topic} è stato aggiornato|Nella copia di lavoro è comparsa una nota. Il fascicolo SIG-{run} attende ancora la tua firma. {other}
"""),
    case("documents", "two_export_artifacts", "keep_both", "same", """
en|Export ready: {topic}|PDF export EXP-{run} is available under Exports. It keeps the print layout. {ref}|Export ready: {topic}|CSV export EXP-{next_run} is available under Exports. It contains the source tables. {other}
de|Export fertig: {topic}|Der PDF-Export EXP-{run} liegt unter Exporte. Er enthält das Drucklayout. {ref}|Export fertig: {topic}|Der CSV-Export EXP-{next_run} liegt unter Exporte. Er enthält die Datentabellen. {other}
fr|Export prêt : {topic}|Le PDF EXP-{run} est disponible dans Exports. Il reprend la mise en page d'impression. {ref}|Export prêt : {topic}|Le CSV EXP-{next_run} est disponible dans Exports. Il contient les tableaux de données. {other}
it|Esportazione pronta: {topic}|Il PDF EXP-{run} è disponibile in Esportazioni con il layout di stampa. {ref}|Esportazione pronta: {topic}|Il CSV EXP-{next_run} è disponibile in Esportazioni con le tabelle di origine. {other}
"""),
    case("documents", "signed_copy_and_live_permissions", "keep_both", "same", """
en|Signed copy of {topic}|The signed PDF and audit record are attached to packet SIG-{run}. {ref}|Permissions updated for {topic}|The workspace copy is now read-only for guests. {other}
de|Unterschriebene Kopie: {topic}|Die unterschriebene PDF-Datei und das Prüfprotokoll liegen dem Paket SIG-{run} bei. {ref}|Berechtigungen für {topic} aktualisiert|Gäste können die Kopie im Arbeitsbereich jetzt nur lesen. {other}
fr|Copie signée de {topic}|Le PDF signé et le journal de signature sont joints au dossier SIG-{run}. {ref}|Droits d'accès actualisés pour {topic}|Les invités peuvent désormais uniquement lire la copie de travail. {other}
it|Copia firmata di {topic}|Il PDF firmato e il registro delle firme sono allegati al fascicolo SIG-{run}. {ref}|Permessi aggiornati per {topic}|Gli ospiti ora possono solo leggere la copia di lavoro. {other}
"""),
    case("documents", "same_file_name_different_workspace", "unrelated", "split", """
en|{topic}: sync started|The workspace copy is syncing. {ref}|{topic}: sync complete|The workspace copy is up to date. {other}
de|{topic}: Synchronisierung gestartet|Die Kopie im Arbeitsbereich wird abgeglichen. {ref}|{topic}: Synchronisierung abgeschlossen|Die Kopie im Arbeitsbereich ist auf dem neuesten Stand. {other}
fr|{topic} : synchronisation lancée|La copie de travail est en cours de synchronisation. {ref}|{topic} : synchronisation terminée|La copie de travail est à jour. {other}
it|{topic}: sincronizzazione avviata|La copia nello spazio di lavoro è in sincronizzazione. {ref}|{topic}: sincronizzazione completata|La copia nello spazio di lavoro è aggiornata. {other}
"""),
    case("documents", "same_workspace_different_document", "unrelated", "other", """
en|Indexing: {topic}|Recent edits should appear in search once indexing finishes. {ref}|Indexed: {topic}|Search can now find the current version. {other}
de|Indexierung: {topic}|Nach der Indexierung sind die letzten Änderungen in der Suche zu finden. {ref}|Indexiert: {topic}|Die aktuelle Fassung erscheint jetzt in der Suche. {other}
fr|Indexation : {topic}|Les derniers changements apparaîtront dans la recherche après l'indexation. {ref}|Indexation terminée : {topic}|La version actuelle est disponible dans la recherche. {other}
it|Indicizzazione: {topic}|Le ultime modifiche appariranno nella ricerca alla fine dell'indicizzazione. {ref}|Indicizzato: {topic}|La versione corrente è ora disponibile nella ricerca. {other}
"""),
    case("documents", "possible_duplicate_title", "keep_both", "ambiguous", """
en|{topic}|A document with this title in {scope} is being synced to the search index.|{topic} is searchable|Search now includes a copy of {topic} in {scope}.
de|{topic}|Ein Dokument mit diesem Titel in {scope} wird gerade für die Suche erfasst.|{topic} ist in der Suche verfügbar|Die Suche findet jetzt eine Kopie von {topic} in {scope}.
fr|{topic}|L'indexation d'un document de ce nom est en cours dans {scope}.|{topic} dans la recherche|La recherche inclut désormais une copie de {topic} dans {scope}.
it|{topic}|L'indice di ricerca sta acquisendo un documento con questo titolo in {scope}.|{topic} compare nella ricerca|La ricerca ora include una copia di {topic} in {scope}.
"""),
    case("jobs", "application_status", "replace", "same", """
en|Application status: {topic}|Application APP-{run} is in the screening queue. {ref}|Application status: {topic}|Application APP-{run} has moved to team review. See the current stage in your candidate portal. {other}
de|Bewerbungsstatus: {topic}|Die Bewerbung APP-{run} wartet auf die Vorauswahl. {ref}|Bewerbungsstatus: {topic}|Die Bewerbung APP-{run} liegt jetzt beim zuständigen Team. Die aktuelle Phase steht im Bewerbungsportal. {other}
fr|Suivi de candidature : {topic}|La candidature APP-{run} attend le premier tri. {ref}|Suivi de candidature : {topic}|L'équipe examine maintenant la candidature APP-{run}. L'étape actuelle figure dans l'espace candidat. {other}
it|Stato della candidatura: {topic}|La candidatura APP-{run} attende la prima valutazione. {ref}|Stato della candidatura: {topic}|La candidatura APP-{run} è passata al team. La fase attuale è visibile nel portale candidati. {other}
"""),
    case("jobs", "interview_time_correction", "replace", "same", """
en|Phone screen for {topic}|Phone screen INT-{run} is on {day} at {time_a} UTC. The recruiter will call you. No confirmation is needed. {ref}|New time for phone screen: {topic}|Phone screen INT-{run} is now on {day} at {time_b} UTC. The recruiter will call you. No confirmation is needed. {other}
de|Telefoninterview für {topic}|Telefoninterview INT-{run} ist am {day} um {time_a} UTC. Das Recruiting ruft dich an. Du brauchst nicht zu bestätigen. {ref}|Neue Uhrzeit für das Telefoninterview: {topic}|Telefoninterview INT-{run} ist am {day} jetzt um {time_b} UTC. Das Recruiting ruft dich an. Du brauchst nicht zu bestätigen. {other}
fr|Entretien téléphonique pour {topic}|Appel INT-{run} le {day} à {time_a} UTC. L'équipe de recrutement t'appellera. Aucune confirmation requise. {ref}|Nouvel horaire d'entretien pour {topic}|Appel INT-{run} déplacé au {day} à {time_b} UTC. L'équipe de recrutement t'appellera. Aucune confirmation requise. {other}
it|Colloquio telefonico per {topic}|Il colloquio INT-{run} è il {day} alle {time_a} UTC. Ti chiamerà il team di selezione. Non serve confermare. {ref}|Nuovo orario del colloquio per {topic}|Il colloquio INT-{run} è ora il {day} alle {time_b} UTC. Ti chiamerà il team di selezione. Non serve confermare. {other}
"""),
    case("jobs", "saved_listing_status", "replace", "same", """
en|Saved job update: {topic}|Applications are paused for the saved listing. {ref}|Saved job update: {topic}|The saved listing is accepting applications again. {other}
de|Gespeicherte Stelle: {topic}|Für die gespeicherte Stelle nehmen wir gerade keine Bewerbungen an. {ref}|Gespeicherte Stelle: {topic}|Für die gespeicherte Stelle sind wieder Bewerbungen möglich. {other}
fr|Offre enregistrée : {topic}|Les candidatures sont suspendues pour cette offre. {ref}|Offre enregistrée : {topic}|Cette offre accepte de nouveau les candidatures. {other}
it|Annuncio salvato: {topic}|Le candidature per l'annuncio salvato sono sospese. {ref}|Annuncio salvato: {topic}|L'annuncio salvato accetta di nuovo candidature. {other}
"""),
    case("jobs", "application_window_projection", "replace", "same", """
en|Closing time for saved listing: {topic}|The posting is scheduled to close at {time_a} UTC on {day}. {ref}|Closing time changed: {topic}|The posting now closes at {time_b} UTC on {day}. {other}
de|Bewerbungsschluss für {topic}|Die gespeicherte Ausschreibung endet am {day} um {time_a} UTC. {ref}|Bewerbungsschluss verschoben: {topic}|Die Ausschreibung endet am {day} jetzt um {time_b} UTC. {other}
fr|Clôture de l'offre enregistrée : {topic}|L'offre doit fermer le {day} à {time_a} UTC. {ref}|Nouvelle heure de clôture : {topic}|L'offre ferme désormais le {day} à {time_b} UTC. {other}
it|Chiusura dell'annuncio salvato: {topic}|La chiusura è programmata per il {day} alle {time_a} UTC. {ref}|Nuovo orario di chiusura: {topic}|L'annuncio ora chiude il {day} alle {time_b} UTC. {other}
"""),
    case("jobs", "resume_indexing", "replace", "same", """
en|Processing résumé for {topic}|Upload CV-{run} is being processed. The attachment status is processing. {ref}|Résumé ready for {topic}|Upload CV-{run} has finished processing. The attachment status is ready. {other}
de|Lebenslauf für {topic} wird verarbeitet|Der Anhang CV-{run} wird gerade eingelesen. {ref}|Lebenslauf für {topic} ist verfügbar|Die Verarbeitung von CV-{run} ist abgeschlossen. Der Anhang ist verfügbar. {other}
fr|Traitement du CV pour {topic}|Le fichier CV-{run} est en cours de traitement. {ref}|CV disponible pour {topic}|Le traitement du fichier CV-{run} est terminé. La pièce jointe est disponible. {other}
it|Curriculum in elaborazione per {topic}|Il file CV-{run} è in elaborazione. {ref}|Curriculum disponibile per {topic}|L'elaborazione di CV-{run} è terminata. L'allegato è disponibile. {other}
"""),
    case("jobs", "assessment_outstanding", "keep_both", "same", """
en|Assessment due for {topic}|Submit exercise EX-{run} by {time_a} UTC on {day} through the candidate portal. {ref}|{topic}: your application is in team review|The team has your application. Submit EX-{run} separately by the original deadline. {other}
de|Aufgabe für {topic} steht aus|Reiche die Aufgabe EX-{run} bis zum {day}, {time_a} UTC, im Bewerbungsportal ein. {ref}|{topic}: Das Team prüft deine Bewerbung|Die Bewerbung liegt beim Team. Für EX-{run} gilt weiter die ursprüngliche Frist. {other}
fr|Exercice à rendre pour {topic}|Dépose l'exercice EX-{run} dans l'espace candidat avant le {day} à {time_a} UTC. {ref}|{topic} : l'équipe examine ta candidature|L'équipe a reçu ta candidature. Le délai initial reste valable pour l'exercice EX-{run}. {other}
it|Esercizio da consegnare per {topic}|Carica l'esercizio EX-{run} nel portale entro il {day} alle {time_a} UTC. {ref}|{topic}: il team sta valutando la candidatura|Il team ha ricevuto la candidatura. Per EX-{run} resta valida la scadenza iniziale. {other}
"""),
    case("jobs", "application_receipt_and_status", "keep_both", "same", """
en|Application received: {topic}|Receipt APP-{run} records your submission on {day} at {time_a} UTC. Keep it for your records. {ref}|Screening started: {topic}|The recruitment team has started screening application APP-{run}. {other}
de|Bewerbung eingegangen: {topic}|Die Eingangsbestätigung APP-{run} dokumentiert deine Einreichung am {day} um {time_a} UTC. {ref}|Vorauswahl läuft: {topic}|Das Recruiting hat mit der Sichtung von APP-{run} begonnen. {other}
fr|Candidature reçue : {topic}|Le reçu APP-{run} atteste du dépôt le {day} à {time_a} UTC. Conserve-le dans tes dossiers. {ref}|Examen de la candidature : {topic}|L'équipe de recrutement a commencé à examiner APP-{run}. {other}
it|Candidatura ricevuta: {topic}|La ricevuta APP-{run} attesta l'invio del {day} alle {time_a} UTC. Conservala. {ref}|Valutazione avviata: {topic}|Il team di selezione ha iniziato a esaminare APP-{run}. {other}
"""),
    case("jobs", "interview_sessions", "keep_both", "same", """
en|Interview confirmed: {topic}|Interview INT-{run} with the hiring manager is on {day} at {time_a} UTC. The join link is on that booking. {ref}|Interview confirmed: {topic}|Interview INT-{next_run} with the team is on {day} at {time_b} UTC. Use the link on the team booking. {other}
de|Interview bestätigt: {topic}|Interview INT-{run} mit der verantwortlichen Führungskraft ist am {day} um {time_a} UTC. Der Link steht in der Buchung. {ref}|Interview bestätigt: {topic}|Interview INT-{next_run} mit dem Team ist am {day} um {time_b} UTC. Der Link steht in der Buchung für das Teamgespräch. {other}
fr|Entretien confirmé : {topic}|Entretien INT-{run} avec la personne responsable du recrutement le {day} à {time_a} UTC. Le lien figure dans ce rendez-vous. {ref}|Entretien confirmé : {topic}|Entretien INT-{next_run} avec l'équipe le {day} à {time_b} UTC. Utilise le lien de ce rendez-vous. {other}
it|Colloquio confermato: {topic}|Colloquio INT-{run} con il responsabile il {day} alle {time_a} UTC. Il link è nella prenotazione. {ref}|Colloquio confermato: {topic}|Colloquio INT-{next_run} con il team il {day} alle {time_b} UTC. Usa il link della prenotazione del team. {other}
"""),
    case("jobs", "independent_recruiter_notes", "keep_both", "same", """
en|Recruiter note: {topic}|{task_a} {ref}|Recruiter note: {topic}|{task_b} {other}
de|Nachricht vom Recruiting: {topic}|{task_a} {ref}|Nachricht vom Recruiting: {topic}|{task_b} {other}
fr|Message du recrutement : {topic}|{task_a} {ref}|Message du recrutement : {topic}|{task_b} {other}
it|Nota del team di selezione: {topic}|{task_a} {ref}|Nota del team di selezione: {topic}|{task_b} {other}
"""),
    case("jobs", "same_role_different_requisition", "unrelated", "other", """
en|Saved job: {topic}|The posting for {place_a} is accepting applications. {ref}|Saved job: {topic}|The posting for {place_b} has closed. {other}
de|Gespeicherte Stelle: {topic}|Für die Ausschreibung in {place_a} sind Bewerbungen möglich. {ref}|Gespeicherte Stelle: {topic}|Die Ausschreibung in {place_b} wurde geschlossen. {other}
fr|Offre enregistrée : {topic}|L'offre à {place_a} accepte les candidatures. {ref}|Offre enregistrée : {topic}|L'offre à {place_b} est clôturée. {other}
it|Annuncio salvato: {topic}|La posizione a {place_a} accetta candidature. {ref}|Annuncio salvato: {topic}|La posizione a {place_b} è chiusa. {other}
"""),
    case("jobs", "same_requisition_number_different_employer", "unrelated", "split", """
en|Application status: {topic}|The employer is screening applications. {ref}|Application status: {topic}|The employer has moved this application to team review. {other}
de|Bewerbungsstatus: {topic}|Der Arbeitgeber prüft gerade die eingegangenen Bewerbungen. {ref}|Bewerbungsstatus: {topic}|Diese Bewerbung liegt jetzt beim zuständigen Team. {other}
fr|Suivi de candidature : {topic}|L'employeur examine les candidatures reçues. {ref}|Suivi de candidature : {topic}|L'employeur a transmis cette candidature à son équipe. {other}
it|Stato della candidatura: {topic}|L'azienda sta esaminando le candidature. {ref}|Stato della candidatura: {topic}|L'azienda ha passato questa candidatura al team. {other}
"""),
    case("jobs", "ambiguous_role_digest", "keep_both", "ambiguous", """
en|Application update: {topic}|One of your {topic} applications is still in screening. Open the candidate dashboard for details.|Application update: {topic}|A team opened your application for {topic}. See recent activity in the dashboard.
de|Bewerbungsstatus: {topic}|Eine deiner Bewerbungen für {topic} ist noch in der Vorauswahl. Die Details stehen im Portal.|Bewerbungsstatus: {topic}|Ein Team hat deine Bewerbung für {topic} geöffnet. Die Aktivität steht im Portal.
fr|Suivi de candidature : {topic}|Une de tes candidatures pour {topic} est en cours d'examen. Consulte l'espace candidat.|Suivi de candidature : {topic}|Une équipe a ouvert ta candidature pour {topic}. L'activité récente figure dans l'espace candidat.
it|Aggiornamento candidatura: {topic}|Una delle tue candidature per {topic} è ancora in valutazione. I dettagli sono nel portale.|Aggiornamento candidatura: {topic}|Un team ha aperto la tua candidatura per {topic}. L'attività recente è nel portale.
"""),
]

ALTERNATE_MESSAGES = {
    "missing_pull_request_reference": translated_messages("""
en|Workflow on {branch} needs a runner|{scope} has jobs waiting for capacity. Affected check: {check}.|{scope}: runner picked up work|A job on {branch} has moved to a runner. Affected check: {check}.
de|Workflow auf {branch} wartet auf einen Runner|In {scope} warten Jobs auf freie Kapazität. Betroffener Check: {check}.|{scope}: Runner hat einen Job übernommen|Ein Job auf {branch} läuft jetzt auf einem Runner. Betroffener Check: {check}.
fr|Le workflow sur {branch} attend un runner|Des jobs attendent une place dans {scope}. Contrôle concerné : {check}.|{scope} : un runner a pris un job|Un job sur {branch} est passé sur un runner. Contrôle concerné : {check}.
it|Il workflow su {branch} attende un runner|Alcuni job in {scope} aspettano che si liberi posto. Controllo: {check}.|{scope}: un runner ha preso un job|Un job su {branch} è passato a un runner. Controllo: {check}.
"""),
    "possible_duplicate_title": translated_messages("""
en|Today's index update in {scope}|Pending: {topic}. A copy with that title was added to the queue at {time_a} UTC.|Index update finished in {scope}|Ready: {topic}. Search now returns a document with that title.
de|Heutige Aktualisierung der Suche in {scope}|Ausstehend: {topic}. Eine Kopie mit diesem Titel kam um {time_a} UTC in die Warteschlange.|Suchindex in {scope} aktualisiert|Verfügbar: {topic}. Die Suche liefert ein Dokument mit diesem Titel.
fr|Indexation du jour dans {scope}|En attente : {topic}. Une copie portant ce titre a rejoint la file à {time_a} UTC.|Indexation terminée dans {scope}|Disponible : {topic}. La recherche renvoie un document qui porte ce titre.
it|Indicizzazione di oggi in {scope}|In attesa: {topic}. Una copia con quel titolo è stata messa in coda alle {time_a} UTC.|Indicizzazione terminata in {scope}|Disponibile: {topic}. La ricerca restituisce un documento con quel titolo.
"""),
    "ambiguous_role_digest": translated_messages("""
en|Screening in progress for {topic}|There was application activity at {time_a} UTC. See the status list for your submissions.|{topic} has a new status|An application is marked in team review. Check your recent applications for details.
de|Vorauswahl für {topic} läuft|Um {time_a} UTC gab es eine Aktivität. Mehr steht in deiner Bewerbungsübersicht.|Neuer Status für {topic}|Eine Bewerbung ist jetzt in Prüfung beim Team. Details stehen bei deinen letzten Bewerbungen.
fr|Premier examen pour {topic}|Activité enregistrée à {time_a} UTC. Le détail figure dans la liste des candidatures.|Nouveau statut pour {topic}|Une candidature est en cours d'examen par l'équipe. Consulte tes candidatures récentes.
it|Prima valutazione per {topic}|Nuova attività alle {time_a} UTC. Consulta l'elenco delle candidature per i dettagli.|Nuovo stato per {topic}|Una candidatura è in valutazione presso il team. Controlla le candidature recenti.
"""),
    "check_rerun": translated_messages("""
en|Runner timed out: {check}|No result on {revision}. The workflow will retry this check automatically. {ref}|{check} passed|Green on {revision} after retrying the timed-out job for {topic}. {other}
de|Runner-Timeout: {check}|Auf {revision} gibt es kein Ergebnis. Der Workflow wiederholt den Check automatisch. {ref}|{check} erfolgreich|Der erneute Lauf für {topic} auf {revision} ist grün. {other}
fr|Runner bloqué sur {check}|Pas de résultat sur {revision}. Le workflow relancera ce contrôle automatiquement. {ref}|{check} a réussi|Le contrôle de {topic} est passé sur {revision} après la relance. {other}
it|Runner scaduto: {check}|Nessun risultato su {revision}. Il workflow ripeterà il controllo in automatico. {ref}|{check} superato|Controllo verde su {revision} dopo il nuovo tentativo per {topic}. {other}
"""),
    "independent_review_comments": translated_messages("""
en|{topic} · review thread|{task_a} Open thread in {file} at line {line}. {ref}|{topic} · review thread|{task_b} Open thread in {other_file} at line {other_line}. {other}
de|Diskussion im Review zu {topic}|{task_a} Offene Diskussion in {file}, Zeile {line}. {ref}|Diskussion im Review zu {topic}|{task_b} Offene Diskussion in {other_file}, Zeile {other_line}. {other}
fr|Discussion de revue sur {topic}|{task_a} Fil ouvert dans {file}, ligne {line}. {ref}|Discussion de revue sur {topic}|{task_b} Fil ouvert dans {other_file}, ligne {other_line}. {other}
it|Discussione di revisione su {topic}|{task_a} Discussione aperta in {file}, riga {line}. {ref}|Discussione di revisione su {topic}|{task_b} Discussione aperta in {other_file}, riga {other_line}. {other}
"""),
    "review_required_checks_passed": translated_messages("""
en|{topic} needs your review|Can you approve the change to {file}? You're the assigned code owner. {ref}|Checks are green for {topic}|All required jobs passed on {revision}. {other}
de|Dein Review für {topic} fehlt|Kannst du die Änderung in {file} freigeben? Du bist als Code Owner eingetragen. {ref}|Checks für {topic} sind grün|Alle erforderlichen Jobs auf {revision} waren erfolgreich. {other}
fr|Revue attendue pour {topic}|Peux-tu approuver la modification de {file} ? Tu es responsable du fichier. {ref}|Contrôles au vert pour {topic}|Tous les jobs obligatoires sur {revision} ont réussi. {other}
it|{topic} attende la tua revisione|Puoi approvare la modifica a {file}? Sei il code owner assegnato. {ref}|Controlli verdi per {topic}|Tutti i job obbligatori su {revision} sono passati. {other}
"""),
    "export_progress": translated_messages("""
en|We're preparing your PDF|The export for {topic} is waiting to render. Job EXP-{run}. {ref}|Download your PDF|The PDF for {topic} has rendered. Find EXP-{run} in Exports. {other}
de|Deine PDF-Datei wird vorbereitet|Der Export von {topic} wartet auf die Verarbeitung. Auftrag EXP-{run}. {ref}|PDF-Datei herunterladen|Die PDF-Datei für {topic} ist fertig. Du findest EXP-{run} unter Exporte. {other}
fr|Ton PDF est en préparation|Le rendu de {topic} est en attente. Demande EXP-{run}. {ref}|Télécharger ton PDF|Le PDF de {topic} est prêt. Retrouve EXP-{run} dans Exports. {other}
it|Il PDF è in preparazione|L'esportazione di {topic} è in attesa. Richiesta EXP-{run}. {ref}|Scarica il PDF|Il PDF di {topic} è pronto. Trovi EXP-{run} in Esportazioni. {other}
"""),
    "comments_in_different_sections": translated_messages("""
en|Someone commented on page {number}|In {topic}: {task_a} {ref}|Someone commented on page {next_number}|In {topic}: {task_b} {other}
de|Kommentar auf Seite {number}|In {topic}: {task_a} {ref}|Kommentar auf Seite {next_number}|In {topic}: {task_b} {other}
fr|Commentaire à la page {number}|Dans {topic} : {task_a} {ref}|Commentaire à la page {next_number}|Dans {topic} : {task_b} {other}
it|Commento a pagina {number}|In {topic}: {task_a} {ref}|Commento a pagina {next_number}|In {topic}: {task_b} {other}
"""),
    "signature_still_due": translated_messages("""
en|{topic} · signature request SIG-{run}|Your signature is due on {day} at {time_a} UTC. Open the Signatures tab to sign. {ref}|{topic} · comment added|{task_a} {other}
de|{topic} · Signaturanfrage SIG-{run}|Deine Unterschrift ist bis zum {day}, {time_a} UTC, fällig. Öffne den Tab Unterschriften. {ref}|{topic} · neuer Kommentar|{task_a} {other}
fr|{topic} · demande de signature SIG-{run}|Signe avant le {day} à {time_a} UTC depuis l'onglet Signatures. {ref}|{topic} · nouveau commentaire|{task_a} {other}
it|{topic} · richiesta di firma SIG-{run}|Firma entro il {day} alle {time_a} UTC dalla scheda Firme. {ref}|{topic} · nuovo commento|{task_a} {other}
"""),
    "application_status": translated_messages("""
en|Application APP-{run} is under review|Recruiting is doing the first pass for {topic}. {ref}|Updated stage for APP-{run}|The hiring team has picked up your application for {topic}. {other}
de|Bewerbung APP-{run} wird geprüft|Das Recruiting macht die Vorauswahl für {topic}. {ref}|Neue Bewerbungsphase für APP-{run}|Das zuständige Team prüft deine Bewerbung für {topic}. {other}
fr|Candidature APP-{run} en cours d'examen|Le recrutement fait un premier tri pour {topic}. {ref}|Nouvelle étape pour APP-{run}|L'équipe qui recrute pour {topic} a repris ta candidature. {other}
it|Candidatura APP-{run} in valutazione|Il team di selezione fa una prima valutazione per {topic}. {ref}|Nuova fase per APP-{run}|Il reparto che assume per {topic} ha preso in carico la tua candidatura. {other}
"""),
    "assessment_outstanding": translated_messages("""
en|{topic} · exercise EX-{run}|The upload is due on {day} at {time_a} UTC. Send the working file in the portal. {ref}|Recruiter update for {topic}|A recruiter has picked up your application for screening. {other}
de|{topic} · Aufgabe EX-{run}|Lade die bearbeitete Datei bis zum {day}, {time_a} UTC, im Portal hoch. {ref}|Neues vom Recruiting zu {topic}|Das Recruiting hat mit der Sichtung deiner Bewerbung begonnen. {other}
fr|{topic} · exercice EX-{run}|Dépose le fichier de travail dans l'espace candidat avant le {day} à {time_a} UTC. {ref}|Actualité de recrutement pour {topic}|L'équipe de recrutement a commencé à lire ta candidature. {other}
it|{topic} · esercizio EX-{run}|Carica il file di lavoro nel portale entro il {day} alle {time_a} UTC. {ref}|Aggiornamento sulla selezione per {topic}|Il team di selezione ha iniziato a leggere la tua candidatura. {other}
"""),
    "application_receipt_and_status": translated_messages("""
en|Confirmation APP-{run}|This confirms the submission for {topic} on {day} at {time_a} UTC. Save this number if you need to contact support about the submission. {ref}|{topic} is in review|See the review stage under your active applications. {other}
de|Eingangsbestätigung APP-{run}|Deine Bewerbung für {topic} ist am {day} um {time_a} UTC eingegangen. Bei Rückfragen hilft dir diese Nummer. {ref}|Bewerbung für {topic} in Prüfung|Du siehst den Stand bei deinen laufenden Bewerbungen. {other}
fr|Confirmation APP-{run}|Ta candidature pour {topic} a été déposée le {day} à {time_a} UTC. Garde ce numéro si tu dois contacter l'assistance. {ref}|Candidature pour {topic} en cours d'examen|Consulte tes candidatures en cours pour suivre l'examen. {other}
it|Conferma APP-{run}|La candidatura per {topic} è stata inviata il {day} alle {time_a} UTC. Conserva il numero per eventuali richieste di assistenza. {ref}|Candidatura per {topic} in valutazione|Controlla lo stato tra le candidature attive. {other}
"""),
}


def localized_rows(table):
    rows = tuple(tuple(line.strip().split("|")) for line in table.strip().splitlines())
    if any(len(row) != len(LANGUAGES) or not all(row) for row in rows):
        raise ValueError("Expected one cell per language")
    return rows


TOPICS = {
    "github": localized_rows("""
    Cache keys for image previews|Cache-Schlüssel für Bildvorschauen|Clés de cache des aperçus|Chiavi cache per le anteprime
    Retry bulk imports|Stapelimporte erneut versuchen|Relance des imports groupés|Nuovo tentativo per le importazioni in blocco
    Add draft filters|Entwurfsfilter ergänzen|Ajouter des filtres de brouillons|Aggiungere filtri per le bozze
    Fix the print footer|Druckfußzeile korrigieren|Corriger le pied de page d'impression|Correggere il piè di pagina di stampa
    Add CSV field mapping|CSV-Felder zuordnen|Ajouter la correspondance des champs CSV|Aggiungere la mappatura dei campi CSV
    Update keyboard navigation|Tastaturnavigation aktualisieren|Adapter la navigation clavier|Aggiornare la navigazione da tastiera
    Move queue metrics|Metriken der Warteschlange verschieben|Déplacer les métriques de la file|Spostare le metriche della coda
    Fix weekend dates|Wochenenddaten korrigieren|Corriger les dates de week-end|Correggere le date del fine settimana
    Batch thumbnail updates|Miniaturansichten gesammelt aktualisieren|Grouper les mises à jour des miniatures|Raggruppare gli aggiornamenti delle miniature
    Hide archived sections|Archivierte Abschnitte ausblenden|Masquer les sections archivées|Nascondere le sezioni archiviate
    Preserve column widths|Spaltenbreiten beibehalten|Conserver la largeur des colonnes|Conservare la larghezza delle colonne
    Clean up the export log|Exportprotokoll aufräumen|Nettoyer le journal des exports|Ripulire il registro delle esportazioni
    """),
    "documents": localized_rows("""
    Studio handover|Studioübergabe|Passation de l'atelier|Passaggio di consegne dello studio
    Winter stock count|Winterinventur|Inventaire d'hiver|Inventario invernale
    Volunteer rota|Einsatzplan für Freiwillige|Planning des bénévoles|Turni dei volontari
    Press kit inventory|Inventar der Pressemappe|Inventaire du dossier de presse|Inventario della cartella stampa
    Workshop loan list|Ausleihliste der Werkstatt|Liste des prêts de l'atelier|Elenco dei prestiti del laboratorio
    Supplier checklist|Lieferanten-Checkliste|Liste de contrôle des fournisseurs|Lista di controllo dei fornitori
    Customer research notes|Notizen zur Kundenbefragung|Notes d'étude client|Appunti di ricerca sui clienti
    Distribution map|Verteilerkarte|Carte de distribution|Mappa della distribuzione
    Trial budget|Budget für den Probelauf|Budget de l'essai|Budget della prova
    Exhibit floor plan|Grundriss der Ausstellung|Plan de l'exposition|Planimetria della mostra
    Translation schedule|Übersetzungsplan|Calendrier des traductions|Calendario delle traduzioni
    Office move tracker|Plan für den Büroumzug|Suivi du déménagement des bureaux|Piano del trasloco dell'ufficio
    """),
    "jobs": localized_rows("""
    Materials planner|Materialplaner|Gestionnaire des matières|Pianificatore dei materiali
    Studio coordinator|Studiokoordinator|Coordination de studio|Coordinamento dello studio
    Customer operations associate|Mitarbeit im Kundenservice|Opérations clientèle|Addetto alle operazioni clienti
    Product designer|Produktdesigner|Designer produit|Progettista di prodotto
    Warehouse supervisor|Schichtleitung im Lager|Responsable d'entrepôt|Responsabile di magazzino
    Technical editor|Technische Redaktion|Rédaction technique|Redattore tecnico
    Clinical scheduling assistant|Assistenz für Terminplanung in der Klinik|Assistant de planification clinique|Assistente alla pianificazione clinica
    Logistics analyst|Logistikanalyst|Analyste logistique|Analista logistico
    Lighting technician|Lichttechniker|Technicien lumière|Tecnico delle luci
    Data quality specialist|Fachkraft für Datenqualität|Spécialiste qualité des données|Specialista della qualità dei dati
    Maintenance planner|Instandhaltungsplaner|Planificateur de maintenance|Pianificatore della manutenzione
    Learning coordinator|Koordination Weiterbildung|Coordination de formation|Coordinamento della formazione
    """),
}

TASKS = {
    "github": localized_rows("""
    Can we keep the old schema name in the migration?|Können wir den alten Schemanamen in der Migration beibehalten?|On peut garder l'ancien nom du schéma dans la migration ?|Possiamo tenere il vecchio nome dello schema nella migrazione?
    Please cover an empty response in this test.|Bitte decke in dem Test auch eine leere Antwort ab.|Ajoute le cas d'une réponse vide dans ce test.|Aggiungi a questo test il caso della risposta vuota.
    Why does this reset the page after a retry?|Warum springt das nach einem neuen Versuch auf die erste Seite?|Pourquoi revenir en première page après une relance ?|Perché dopo un nuovo tentativo si torna alla prima pagina?
    The timer survives when the drawer closes.|Der Timer läuft weiter, wenn die Seitenleiste schließt.|Le minuteur continue après la fermeture du panneau.|Il timer continua dopo la chiusura del pannello.
    Could the message include the column name?|Kann die Meldung den Namen der Spalte nennen?|On peut mettre le nom de la colonne dans le message ?|Il messaggio può indicare il nome della colonna?
    This order changes when two timestamps match.|Die Reihenfolge ändert sich bei zwei gleichen Zeitstempeln.|L'ordre change quand deux horodatages sont identiques.|L'ordine cambia quando due orari coincidono.
    Add a case for a file name with a space.|Bitte teste auch einen Dateinamen mit Leerzeichen.|Ajoute un cas avec une espace dans le nom du fichier.|Aggiungi un caso con uno spazio nel nome del file.
    The focus ring lands on the row below.|Der Fokusrahmen landet in der Zeile darunter.|Le focus passe à la ligne du dessous.|L'indicatore del focus finisce sulla riga sotto.
    """),
    "documents": localized_rows("""
    Do we still need a separate column for deposits?|Brauchen wir noch eine eigene Spalte für Anzahlungen?|Il faut encore une colonne pour les acomptes ?|Serve ancora una colonna a parte per gli acconti?
    The delivery date here differs from the figure in the appendix.|Hier steht ein anderes Lieferdatum als im Anhang.|La date de livraison diffère de celle de l'annexe.|La data di consegna qui è diversa da quella in appendice.
    Please check whether the weekend shift has cover.|Bitte prüfe, ob die Wochenendschicht besetzt ist.|Vérifie si le créneau du week-end est couvert.|Controlla se il turno del fine settimana è coperto.
    Can we confirm the two rooms marked as provisional?|Können wir die beiden vorläufigen Räume bestätigen?|On peut confirmer les deux salles marquées comme provisoires ?|Possiamo confermare le due sale segnate come provvisorie?
    Please confirm who owns the pickup on the second day.|Bitte kläre, wer am zweiten Tag die Abholung übernimmt.|Confirme qui s'occupe de l'enlèvement le deuxième jour.|Conferma chi si occupa del ritiro il secondo giorno.
    The vendor count on this page is one short.|Auf dieser Seite fehlt ein Anbieter in der Summe.|Il manque un fournisseur dans le total de cette page.|Nel totale di questa pagina manca un fornitore.
    Can we use the shorter name in the chart legend?|Können wir in der Diagrammlegende den kürzeren Namen verwenden?|On peut utiliser le nom court dans la légende ?|Possiamo usare il nome breve nella legenda?
    Please add the date of the last stock check.|Bitte ergänze das Datum der letzten Bestandskontrolle.|Ajoute la date du dernier contrôle de stock.|Aggiungi la data dell'ultima verifica delle scorte.
    """),
    "jobs": localized_rows("""
    Could you confirm which office you'd use on Tuesdays?|Kannst du bestätigen, in welchem Büro du dienstags arbeiten würdest?|Dans quel bureau pourrais-tu travailler le mardi ?|Puoi confermare in quale sede lavoreresti il martedì?
    Please upload the work sample mentioned in your application.|Bitte lade die Arbeitsprobe aus deiner Bewerbung hoch.|Ajoute l'exemple de travail cité dans ta candidature.|Carica l'esempio di lavoro citato nella candidatura.
    Would you be able to start in the middle of the month?|Könntest du Mitte des Monats anfangen?|Pourrais-tu commencer au milieu du mois ?|Potresti iniziare a metà mese?
    Please send a time window for a short call next week.|Nenne bitte ein Zeitfenster für ein kurzes Gespräch nächste Woche.|Envoie un créneau pour un court appel la semaine prochaine.|Mandaci una fascia oraria per una breve chiamata la prossima settimana.
    Can you confirm your notice period in the portal?|Kannst du deine Kündigungsfrist im Portal bestätigen?|Peux-tu confirmer ton préavis dans l'espace candidat ?|Puoi confermare il tuo periodo di preavviso nel portale?
    Let us know whether the early shift works for you.|Sag uns bitte, ob die Frühschicht für dich passt.|Dis-nous si le service du matin te convient.|Facci sapere se il turno del mattino va bene per te.
    Please add a description of your part in the sample project.|Bitte beschreibe deinen Beitrag zum Beispielprojekt.|Décris ta contribution au projet fourni en exemple.|Descrivi il tuo contributo al progetto di esempio.
    Which language would you prefer for the interview?|In welcher Sprache möchtest du das Interview führen?|Dans quelle langue préfères-tu passer l'entretien ?|In quale lingua preferisci fare il colloquio?
    """),
}

SCOPES = {
    "github": (
        "bisque-tools/queue-view", "copper-workbench/exporter",
        "alder-compass/relay", "halflight-tools/workbench",
        "silt-studio/indexer", "fable-quay/scheduler",
        "cedar-works/column-kit", "cloudmill-labs/studio",
    ),
    "documents": (
        "Orchard Kiln", "Cedar Beam", "Inkstone Depot", "Ripple Foundry",
        "Kestrel Workshop", "Saffron Annex", "Glass Quay", "Fir Desk",
    ),
    "jobs": (
        "Pebble Lantern Studio", "Larch Shuttle Works", "Tealwing Supply",
        "Juniper Loom Group", "Mica Wharf Services", "Tern Foundry Labs",
        "Silt Harbor Cooperative", "Kiteglass Operations",
    ),
}

CHECKS = (
    "web-smoke", "lint:templates", "schema-diff", "test:worker",
    "browser-firefox", "package-build", "integration-db", "docs-preview",
)
FILES = (
    "src/imports.ts", "src/toolbar.ts", "test/filters.spec.ts", "src/preview.ts",
    "docs/columns.md", "src/queue.ts", "test/export.spec.ts", "src/cache.ts",
)
CITIES = ("Basel", "Lugano", "Bern", "Fribourg", "Chiasso", "Genève", "Biel", "Neuchâtel")


def reference(domain, scope, digits, style):
    if domain == "github":
        forms = (
            f"{scope}#{digits}",
            f"[{scope}] #{digits:06}",
            f"{scope}/pull/{digits}",
            f"{scope} · PR #{digits}",
        )
    else:
        upper, lower, noun = (
            ("DOC", "doc", "Doc") if domain == "documents" else ("REQ", "req", "Req")
        )
        forms = (
            f"{scope} · {upper}-{digits}",
            f"[{scope}] {upper}-{digits:06}",
            f"{scope}/{lower}/{digits}",
            f"{scope} · {noun} #{digits}",
        )
    return forms[style]


def values_for(spec, language_index, sample, rng):
    domain = spec.domain
    topic = TOPICS[domain][sample % len(TOPICS[domain])][language_index]
    scope, other_scope = rng.sample(SCOPES[domain], 2)
    primary, secondary = rng.sample(range(8), 2)
    if spec.identity == "ambiguous" and domain == "github":
        scope = SCOPES[domain][sample // len(CHECKS)]
        primary = sample % len(CHECKS)
    digits = rng.randrange(1100, 9998)
    different_digits = rng.choice((
        digits + 1, digits - 1, digits + 10, digits - 10,
    ))
    if spec.identity != "split":
        other_scope = scope
    if spec.identity != "other":
        different_digits = digits
    style_a = rng.randrange(4)
    style_b = style_a if sample % 4 == 0 else (style_a + rng.randrange(1, 4)) % 4

    number = rng.randrange(2, 9)
    position = rng.randrange(3, 22)
    run = rng.randrange(124, 8891)
    hour = rng.randrange(8, 14)
    minute_a, minute_b = rng.sample((0, 15, 20, 30, 45), 2)
    hour_b = hour + rng.choice((-2, -1, 0, 1, 2, 3))
    return {
        "topic": topic,
        "scope": scope,
        "ref": reference(domain, scope, digits, style_a),
        "other": reference(domain, other_scope, different_digits, style_b),
        "check": CHECKS[primary],
        "other_check": CHECKS[secondary],
        "file": FILES[primary],
        "other_file": FILES[secondary],
        "task_a": TASKS[domain][primary][language_index],
        "task_b": TASKS[domain][secondary][language_index],
        "place_a": CITIES[primary],
        "place_b": CITIES[secondary],
        "line": rng.randrange(8, 230),
        "other_line": rng.randrange(8, 230),
        "revision": f"{rng.randrange(16**6, 16**7):07x}",
        "branch": rng.choice(("main", "develop", "release/3.8", "release/5.1", "trunk")),
        "environment": rng.choice(("demo-eu", "staging", "preview-west", "prod-ch")),
        "position": position,
        "nearer": rng.randrange(1, position),
        "number": number,
        "next_number": number + 1,
        "run": run,
        "next_run": run + rng.choice((1, 2, 9, 18)),
        "day": f"2031-{rng.randrange(1, 13):02}-{rng.randrange(1, 29):02}",
        "time_a": f"{hour:02}:{minute_a:02}",
        "time_b": f"{hour_b:02}:{minute_b:02}",
    }


def arrival_times(reversed_delivery, rng):
    first_sent = rng.randrange(0, 35)
    second_sent = first_sent + rng.choice((1, 3, 5, 12, 28, 63, 119, 256, 690, 1441))
    fresh_received = second_sent + rng.randrange(0, 17)
    if reversed_delivery:
        return (second_sent, fresh_received), (first_sent, fresh_received + rng.randrange(1, 126))
    first_received = min(fresh_received - 1, first_sent + rng.randrange(0, 36))
    return (first_sent, first_received), (second_sent, fresh_received)


def build_rows():
    rng = random.Random(SEED)
    rows = []
    for spec in CASES:
        for language_index, lang in enumerate(LANGUAGES):
            alternate = ALTERNATE_MESSAGES.get(spec.family, spec.messages)
            delivery_orders = [False, True] * (EXAMPLES_PER_CASE // 2)
            rng.shuffle(delivery_orders)
            for sample, reversed_delivery in enumerate(delivery_orders):
                texts = spec.messages if sample < len(TOPICS[spec.domain]) else alternate
                subjects_and_previews = texts[lang]
                values = values_for(spec, language_index, sample, rng)
                messages = [field.format_map(values) for field in subjects_and_previews]
                left, right = messages[:2], messages[2:]
                timing_a, timing_b = arrival_times(reversed_delivery, rng)
                if reversed_delivery:
                    left, right = right, left

                label = spec.outcome
                if label == "replace":
                    label = "a_replaces_b" if reversed_delivery else "b_replaces_a"
                rows.append({
                    "family": spec.family,
                    "domain": spec.domain,
                    "lang": lang,
                    "a": dict(zip(("subject", "preview", "sent", "received"), (*left, *timing_a))),
                    "b": dict(zip(("subject", "preview", "sent", "received"), (*right, *timing_b))),
                    "label": label,
                })

    rng.shuffle(rows)
    return [{"id": f"work-{index:06}", **row} for index, row in enumerate(rows, start=1)]


def validate(rows):
    specs = {spec.family: spec for spec in CASES}
    if len(specs) != len(CASES):
        raise ValueError("Repeated family name")
    if {spec.domain for spec in CASES} != set(DOMAINS) or not ALTERNATE_MESSAGES.keys() <= specs.keys():
        raise ValueError("Unexpected domain or alternate family")

    counts = Counter()
    text_pairs = set()
    expected_keys = {"id", "family", "domain", "lang", "a", "b", "label"}
    message_keys = {"subject", "preview", "sent", "received"}
    reference_number = re.compile(r"(?:#|/pull/|/doc/|/req/|DOC-|REQ-)(\d{4,6})\b")
    for index, row in enumerate(rows, start=1):
        row_id = row["id"]
        if set(row) != expected_keys or row_id != f"work-{index:06}":
            raise ValueError(f"Invalid row schema or ID: {row_id}")

        spec = specs[row["family"]]
        a, b = row["a"], row["b"]
        for message in (a, b):
            if set(message) != message_keys:
                raise ValueError(f"Invalid message schema: {row_id}")
            if not all(type(message[key]) is int for key in ("sent", "received")):
                raise ValueError(f"Noninteger time: {row_id}")
            if not 0 <= message["sent"] <= message["received"]:
                raise ValueError(f"Invalid message times: {row_id}")
            for field in ("subject", "preview"):
                content = message[field]
                if not isinstance(content, str) or not content.strip() or "\n" in content:
                    raise ValueError(f"Invalid {field}: {row_id}")
                if re.search(r"[@{}]|https?://", content):
                    raise ValueError(f"Unexpected address, URL or placeholder: {row_id}")

        if a["received"] >= b["received"] or a["sent"] == b["sent"]:
            raise ValueError(f"Invalid delivery order: {row_id}")
        reversed_delivery = a["sent"] > b["sent"]
        expected = spec.outcome
        if expected == "replace":
            expected = "a_replaces_b" if reversed_delivery else "b_replaces_a"
        if row["label"] != expected or row["domain"] != spec.domain or row["lang"] not in LANGUAGES:
            raise ValueError(f"Invalid classification: {row_id}")

        scopes_and_numbers = []
        pair = []
        for message in (a, b):
            plain_text = f"{message['subject']} {message['preview']}"
            scopes = [scope for scope in SCOPES[spec.domain] if scope in plain_text]
            numbers = reference_number.findall(plain_text)
            if spec.identity == "ambiguous":
                if numbers:
                    raise ValueError(f"Unexpected reference in ambiguous case: {row_id}")
            else:
                if len(scopes) != 1 or len(numbers) != 1:
                    raise ValueError(f"Expected one scoped reference: {row_id}")
                scopes_and_numbers.append((scopes[0], int(numbers[0])))
            pair.append((message["subject"], message["preview"]))

        if scopes_and_numbers:
            (scope_a, number_a), (scope_b, number_b) = scopes_and_numbers
            actual_identity = (scope_a == scope_b, number_a == number_b)
            if actual_identity != {"same": (True, True), "other": (True, False), "split": (False, True)}[spec.identity]:
                raise ValueError(f"Invalid relationship between references: {row_id}")

        if pair[0] == pair[1]:
            raise ValueError(f"Identical messages: {row_id}")
        pair_key = tuple(sorted(pair))
        if pair_key in text_pairs:
            raise ValueError(f"Duplicate text pair: {row_id}")
        text_pairs.add(pair_key)
        counts[row["family"], row["lang"], reversed_delivery] += 1

    expected_counts = {
        (spec.family, lang, reversed_delivery): EXAMPLES_PER_CASE // 2
        for spec in CASES for lang in LANGUAGES for reversed_delivery in (False, True)
    }
    if counts != expected_counts:
        raise ValueError("Uneven family, language or delivery order coverage")
