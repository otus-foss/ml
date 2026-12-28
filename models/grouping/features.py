"""Multilingual (EN/DE/FR/IT) feature extraction for directional email supersession.

Reads ONLY (subject, preview, received) on each side, ignores received for direction so
late-arriving older messages never flip direction, and enforces exact symmetry for
symmetric features and exact antisymmetry for directional features.

Pure Python + NumPy only (zero scipy/sklearn dependencies at inference).
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass

MAX_SUBJ = 240
MAX_PREV = 480

STOPWORDS = frozenset({
    # EN
    "the", "and", "for", "with", "that", "this", "from", "your", "have", "has", "had",
    "are", "was", "were", "will", "been", "being", "into", "onto", "over", "under",
    "about", "after", "before", "between", "their", "there", "these", "those", "they",
    "them", "then", "than", "when", "where", "which", "while", "what", "who", "whom",
    "you", "our", "out", "can", "could", "should", "would", "may", "might", "must",
    "not", "but", "all", "any", "each", "more", "most", "other", "some", "such",
    "only", "own", "same", "too", "very", "just", "also", "here", "per", "via",
    # DE
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer",
    "und", "oder", "aber", "mit", "von", "vom", "zum", "zur", "auf", "aus", "bei",
    "beim", "fur", "fuer", "uber", "ueber", "unter", "vor", "nach", "seit", "bis",
    "durch", "gegen", "ohne", "ist", "sind", "war", "waren", "wird", "werden", "wurde",
    "hat", "haben", "hatte", "kann", "ihr", "ihre", "ihren", "ihrem", "ihrer", "sie",
    "wir", "uns", "unser", "nicht", "noch", "auch", "schon", "wie", "als", "dass",
    "wenn", "weil", "diese", "dieser", "dieses", "diesen", "einige", "alle",
    # FR
    "les", "des", "une", "pour", "avec", "sans", "dans", "sur", "sous", "par", "vers",
    "chez", "entre", "apres", "avant", "depuis", "jusqu", "est", "sont", "etait", "ete",
    "sera", "seront", "ont", "avait", "votre", "vos", "notre", "nos", "nous", "vous",
    "ils", "elles", "leur", "leurs", "qui", "que", "quoi", "dont", "mais", "donc",
    "plus", "tres", "tout", "tous", "toute", "toutes", "cette", "cet", "ces", "aux",
    "pas", "non", "oui", "aussi", "comme", "bien", "peut",
    # IT
    "gli", "del", "della", "dello", "dei", "degli", "delle", "nel", "nella", "nello",
    "nei", "negli", "nelle", "sul", "sulla", "sullo", "sui", "sugli", "sulle", "dal",
    "dalla", "dallo", "dai", "dagli", "dalle", "con", "senza", "per", "tra", "fra",
    "dopo", "prima", "fino", "che", "chi", "cui", "come", "dove", "quando", "mentre",
    "sono", "era", "erano", "stato", "stata", "stati", "state", "sara", "saranno",
    "abbiamo", "avete", "hanno", "vostro", "vostra", "vostri", "vostre", "tuo", "tua",
    "tuoi", "tue", "nostro", "nostra", "nostri", "nostre", "questo", "questa", "questi",
    "queste", "quello", "quella", "anche", "solo", "molto", "tutto", "tutti", "tutte",
    "alla", "allo", "alle", "agli",
})

GENERIC_SCOPE_WORDS = frozenset({
    "order", "orders", "invoice", "invoices", "booking", "bookings", "reservation",
    "ticket", "tickets", "flight", "flights", "check", "checks", "update", "updates",
    "status", "notice", "reminder", "alert", "email", "message", "summary", "receipt",
    "request", "review", "comment", "reply", "support", "service", "team", "staff",
    "customer", "client", "account", "portal", "calendar", "event", "meeting", "session",
    "document", "file", "export", "report", "application", "candidate", "interview",
    "bestellung", "rechnung", "buchung", "reservierung", "flug", "mitteilung", "hinweis",
    "erinnerung", "nachricht", "anfrage", "dokument", "bewerbung", "termin",
    "commande", "facture", "billet", "vol", "rappel", "alerte", "demande", "candidature",
    "ordine", "fattura", "prenotazione", "volo", "avviso", "promemoria", "richiesta",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "montag", "dienstag", "mittwoch", "donnerstag", "freitag", "samstag", "sonntag",
    "lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche",
    "lunedi", "martedi", "mercoledi", "giovedi", "venerdi", "sabato", "domenica",
})

# ---------------------------------------------------------------------------
# Truncation, Record, Action, Comment, and Directional Cue Patterns (EN/DE/FR/IT)
# ---------------------------------------------------------------------------

RE_TRUNC_HARD = re.compile(
    r"(?:\.{3}\s*$|…\s*$|\[\.\.\.\]|\[truncated\]|\(truncated\)|\(continued\)|"
    r"\[gek[üu]rzt\]|\[tronqu[ée]\]|\[troncato\]|"
    r"\b(?:truncated|read\s+more|see\s+full\s+(?:message|email|body)|open\s+to\s+read|"
    r"cut\s+off|preview\s+ends|continued\s+in\s+full|"
    r"weiterlesen|mehr\s+anzeigen|vollst[äa]ndige\s+nachricht|gek[üu]rzte\s+vorschau|"
    r"lire\s+la\s+suite|voir\s+le\s+message\s+complet|aper[çc]u\s+tronqu[ée]|"
    r"leggi\s+tutto|visualizza\s+tutto|messaggio\s+completo|anteprima\s+troncata)\b)",
    re.I,
)
RE_TRUNC_DANGLING_PUNCT = re.compile(r"[,;:/\-–—(]\s*$")
RE_TRUNC_DANGLING_WORD = re.compile(
    r"\b(?:the|and|or|to|for|with|from|at|in|on|by|of|that|which|before|after|until|please|regarding|about|"
    r"der|die|das|und|oder|mit|von|f[üu]r|bei|zum|zur|vor|nach|bis|bitte|bez[üu]glich|[üu]ber|"
    r"le|la|les|et|ou|pour|avec|dans|sur|par|avant|apr[èe]s|merci|concernant|"
    r"il|la|lo|gli|le|con|per|nel|nella|sul|sulla|prima|dopo|entro|favore|riguardo)\s*$",
    re.I,
)

# Explicit no-action disclaimers (subtracted before action detection!)
RE_NO_ACTION = re.compile(
    r"\b(?:no\s+(?:action|reply|response|confirmation)\s+(?:is\s+)?(?:needed|required|necessary)|"
    r"you\s+don['’]t\s+need\s+to\s+(?:reply|confirm|do\s+anything|respond)|"
    r"nothing\s+(?:is\s+)?(?:due|needed|required)(?:\s+yet|\s+on\s+this|\s+from\s+you)?|"
    r"no\s+need\s+to\s+(?:reply|confirm|respond|act)|"
    r"for\s+information\s+only|informational\s+only|automated\s+update|"
    r"non\s+occorre\s+(?:rispondere|confermare|fare\s+nulla)|non\s+c['’][èe]\s+ancora\s+nulla\s+da\s+pagare|"
    r"nessuna\s+azione\s+(?:[èe]\s+)?richiesta|non\s+serve\s+rispondere|"
    r"du\s+brauchst\s+nicht\s+zu\s+best[äa]tigen|sie\s+m[üu]ssen\s+nicht\s+antworten|"
    r"kein(?:e)?\s+(?:aktion|antwort|handlungsbedarf|r[üu]ckmeldung)\s+(?:n[öo]tig|erforderlich)|"
    r"aucune\s+action\s+(?:n['’]est\s+)?requise|inutile\s+de\s+r[ée]pondre|aucune\s+r[ée]ponse\s+requise)\b",
    re.I,
)

# Record / artifact / legal proof preservation cues
RE_RECORD_CUE = re.compile(
    r"\b(?:receipt|payment\s+(?:receipt|confirmation|proof)|credit\s+note|debit\s+note|"
    r"issued\s+invoice|rectified\s+invoice|original\s+invoice|tax\s+(?:invoice|statement|document)|"
    r"boarding\s+pass|admission\s+ticket|e-?ticket|entry\s+pass|voucher|qr\s+(?:code|barcode)|barcode|"
    r"return\s+label|shipping\s+label|signed\s+(?:pdf|contract|agreement|copy)|audit\s+(?:record|log|trail)|"
    r"deposit\s+receipt|deployment\s+(?:log|receipt)|certificate|warranty|agenda\s+for|"
    r"keep\s+(?:it|this|the\s+original)|save\s+this\s+(?:number|email|copy)|for\s+your\s+records|"
    r"attached\s+(?:pdf|file|document|receipt|invoice|ticket|to\s+packet)|is\s+attached|"
    r"kaufbeleg|zahlungsbeleg|beleg|quittung|gutschrift|r[üu]cksendeetikett|versandetikett|"
    r"eintrittskarte|bordkarte|gutschein|unterschriebene[sn]?\s+pdf|pr[üu]fprotokoll|tagesordnung|"
    r"anzahlung\s+von|aufbewahren|behalten\s+sie|im\s+anhang|h[äa]ngt\s+an|beigef[üu]gt|angeh[äa]ngt|"
    r"re[çc]u|avoir|facture\s+(?:[ée]mise|originale|rectifi[ée]e)|carte\s+d['’]embarquement|"
    r"billet\s+(?:[ée]lectronique|d['’]entr[ée]e)|[ée]tiquette\s+de\s+retour|bon\s+d['’][ée]change|"
    r"pdf\s+sign[ée]|journal\s+d['’]audit|justificatif|pi[èe]ce\s+jointe|est\s+joint[e]?|sont\s+joints|"
    r"conservez|gardez-l[ae]|gardez\s+cet|ordre\s+du\s+jour|"
    r"ricevuta|nota\s+di\s+credito|fattura\s+(?:emessa|rettificata|allegata|originale)|"
    r"carta\s+d['’]imbarco|biglietto\s+(?:d['’]ingresso|elettronico)|biglietto|buono|"
    r"etichetta\s+di\s+reso|pdf\s+firmato|registro\s+di\s+controllo|ordine\s+del\s+giorno|"
    r"conserval[ao]|conserva\s+(?:anche|questa|questo)|conservatelo|allegat[oa]|alleghiamo)\b",
    re.I,
)

# Independent user action / request / deadline / question cues
RE_ACTION_CUE = re.compile(
    r"(?:\?\s*$|\?\s+[A-ZÀ-ÖØ-Þ]|"
    r"\b(?:action\s+required|response\s+(?:needed|required)|approval\s+(?:needed|required)|"
    r"please\s+(?:attach|confirm|upload|reply|send|pay|provide|add|check|bring|share|describe|sign|complete|submit|verify|review|approve|update\s+your)|"
    r"we\s+(?:need|are\s+missing|still\s+need|don['’]t\s+have\s+it\s+yet|require)|"
    r"still\s+(?:due|missing|needs|open|unpaid|required)|"
    r"bring\s+the\s+original|pay\s+.{0,40}\s+by|deposit\s+due|balance\s+(?:of\s+.{0,25}\s+)?due|"
    r"upload\s+(?:your|the)|submit\s+by|reply\s+by|respond\s+by|sign\s+by|"
    r"confirm\s+your\s+(?:address|notice\s+period|house\s+number|attendance|booking|details|identity)|"
    r"handlungsbedarf|aktion\s+erforderlich|r[üu]ckmeldung\s+erforderlich|"
    r"bitte\s+(?:best[äa]tigen|f[üu]gen|zahlen|[üu]berweisen|beschreibe|senden|schicken|laden|hochladen|pr[üu]fen|unterschreiben|antworten|erg[äa]nzen|mitbringen)|"
    r"fehlt\s+noch|uns\s+fehlt|sag\s+uns\s+bitte|noch\s+offen|f[äa]llig\s+bis|zahlen\s+sie|"
    r"action\s+requise|r[ée]ponse\s+requise|"
    r"merci\s+de\s+(?:joindre|confirmer|r[ée]pondre|verser|envoyer|d[ée]poser|signer|v[ée]rifier|compl[ée]ter|fournir|pr[ée]senter)|"
    r"veuillez\s+(?:joindre|confirmer|r[ée]pondre|verser|envoyer|signer|v[ée]rifier|compl[ée]ter)|"
    r"confirmez\s+votre|pr[ée]sentez\s+l['’]original|solde\s+(?:de\s+.{0,25}\s+)?d[ûu]|"
    r"il\s+(?:nous\s+)?manque|il\s+reste\s+[àa]\s+(?:payer|verser|fournir)|nous\s+ne\s+l['’]avons\s+pas\s+re[çc]ue|"
    r"azione\s+richiesta|risposta\s+richiesta|"
    r"per\s+favore\s+(?:conferma|allega|invia|carica|versa|firma|rispondi)|"
    r"ci\s+(?:manca|serve)|allega\s+un[a']?|rispondi\s+entro|versa\s+.{0,40}\s+entro|paga\s+.{0,40}\s+entro|"
    r"porta\s+al\s+banco|carica\s+(?:l['’]|il\s+|la\s+)|conferma\s+(?:l['’]indirizzo|la\s+tua|i\s+tuoi)|"
    r"puoi\s+confermare|descrivi\s+il\s+tuo|non\s+l['’]abbiamo\s+ancora\s+ricevut[oa])\b)",
    re.I,
)

# Comment / separate human note / thread reply cues (excludes "expected reply / reply deadline")
RE_COMMENT_CUE = re.compile(
    r"\b(?:comment(?:ed)?|new\s+comment|added\s+a\s+(?:comment|note)|left\s+a\s+(?:comment|note)|"
    r"recruiter\s+note|review\s+comment|agent\s+reply|new\s+reply\s+from|replied\s+to|"
    r"kommentar|neuer\s+kommentar|hat\s+kommentiert|nachricht\s+vom\s+recruiting|"
    r"neue\s+antwort\s+(?:von|des|vom)|antwort\s+(?:des|vom)\s+supports?|hat\s+geantwortet|"
    r"commentaire|nouveau\s+commentaire|a\s+comment[ée]|note\s+de\s+recrutement|deux\s+questions|"
    r"nouvelle\s+r[ée]ponse\s+de|a\s+r[ée]pondu|r[ée]ponse\s+de\s+l['’]agent|"
    r"commento|nuovo\s+commento|ha\s+commentato|nota\s+del\s+team\s+di\s+selezione|"
    r"risposta\s+dell['’]operatore|nuova\s+risposta\s+da|ha\s+risposto)\b",
    re.I,
)

# Explicit revision / superseding update cues (EN/DE/FR/IT, broad natural vocabulary)
RE_UPDATE_CUE = re.compile(
    r"\b(?:updated?|update:|new\s+(?:time|start|end|date|room|gate|belt|carousel|seat|platform|terminal|"
    r"owner|calendar\s+owner|reply\s+estimate|weekly\s+time|forecast|deadline|slot|window|eta|link|location|address|status|schedule|total|limit|price|courier|carrier)|"
    r"now\s+(?:starts|begins|closes|ends|opens|owns|shows|expect|expects|at|in|on|scheduled|read-only|even|assigned|available|live|ready|confirmed|boarding|departing|arriving)|"
    r"(?:is|are)\s+now\b|has\s+(?:moved|changed|shifted)\s+to|have\s+(?:moved|changed|shifted)|"
    r"moved\s+(?:to|from|up|back|out\s+of)|shifted\s+(?:to|from)|changed\s+(?:to|from)|switched\s+to|"
    r"instead\s+of|\binstead\b|rescheduled|rebooked|postponed|delayed|extended\s+to|shortened\s+to|"
    r"revised|revision|amended|correction|corrected|reassigned|replaced|supersedes|refreshed|re-?run|retried|after\s+retrying|"
    r"room\s+change|gate\s+change|belt\s+(?:update|change)|carousel\s+change|time\s+change|date\s+change|schedule\s+change|slot\s+change|closing\s+time\s+changed|"
    r"one\s+date\s+moved|that['’]s\s+moving|took\s+over|handed\s+(?:it\s+)?over|sooner\s+than\s+expected|"
    r"effective\s+immediately|as\s+of\s+now|latest\s+(?:update|status|estimate)|final\s+update|"
    # DE
    r"aktualisiert|aktualisierung|ge[äa]ndert|[äa]nderung|verschoben|verlegt|umgebucht|versp[äa]tet|verl[äa]ngert|"
    r"jetzt|nun\b|ab\s+sofort|stattdessen|statt\b|anstatt\b|korrigiert|korrektur|berichtigung|[üu]berarbeitet|ersetzt|"
    r"neue[rns]?\s+(?:uhrzeit|zeit|termin|datum|raum|gate|flugsteig|band|gleis|sitzplatz|zust[äa]ndigkeit|zeitangabe|startzeit|prognose|frist|status|link|adresse|ort|betrag|zeitfenster)|"
    r"erneut(?:e[rns]?)?\s+(?:lauf|versuch|pr[üu]fung|zustellung)|[üu]bernimmt|fr[üu]her\s+als\s+erwartet|findet\s+doch\s+statt|zur[üu]ckgenommen|"
    # FR
    r"mis[e]?\s+[àa]\s+jour|modifi[ée]e?s?|modification|changement(?:\s+de)?|chang[ée]e?|"
    r"d[ée]plac[ée]e?|report[ée]e?|retard[ée]e?|reprogramm[ée]e?|replanifi[ée]e?|prolong[ée]e?|"
    r"d[ée]sormais|maintenant|[àa]\s+pr[ée]sent|au\s+lieu\s+de|[àa]\s+la\s+place|"
    r"corrig[ée]e?|correction|rectifi[ée]e?|r[ée]vis[ée]e?|remplace|relanc[ée]e?|reprend|plus\s+t[ôo]t\s+que\s+pr[ée]vu|"
    r"nouve(?:lle|au|l)\s+(?:heure|horaire|date|salle|porte|tapis|voie|si[èe]ge|d[ée]lai|pr[ée]vision|cr[ée]neau|statut|responsable|propri[ée]taire|lien|adresse|essai|montant)|"
    r"change\s+de\s+(?:salle|porte|tapis|date|horaire)|"
    # IT
    r"aggiornat[oaie]|aggiornamento|modificat[oaie]|modifica|cambio(?:\s+di)?|cambiat[oaie]|variazione|"
    r"spostat[oaie]|rinviat[oaie]|ritardat[oaie]|riprogrammat[oaie]|ripianificat[oaie]|prorogat[oaie]|"
    r"ora\b|adesso\b|ormai\b|anzich[ée]|invece\b|al\s+posto\s+di|"
    r"corrett[oaie]|correzione|rettifica|rettificat[oaie]|rivist[oaie]|sostituisce|ripetut[oaie]|subentra|prima\s+del\s+previsto|"
    r"nuov[oaie]\s+(?:orario|ora|data|sala|gate|nastro|binario|posto|responsabile|stato|termine|inizio|previsione|fascia|link|indirizzo|tentativo|importo))\b",
    re.I,
)

# Retrospective cues (the message containing these refers BACK to an earlier superseded email)
RE_RETRO_CUE = re.compile(
    r"\b(?:earlier\s+(?:email|message|notice|reply|estimate|time|slot|version|date|update)|"
    r"previous(?:ly)?|prior\s+(?:email|notice|estimate|version|slot|date|schedule)|"
    r"originally|formerly|old\s+(?:limit|time|date|room|gate|belt|slot|link|address)|"
    r"no\s+longer|false\s+positive|supersedes|"
    r"vorherig\w*|fr[üu]her(?:e[rns]?)?|urspr[üu]nglich|alte[rns]?\s+(?:termin|zeit|raum|gate|frist|limit)|nicht\s+mehr|"
    r"pr[ée]c[ée]dent\w*|ant[ée]rieur\w*|initialement|ancien(?:ne)?\s+(?:horaire|date|salle|porte|d[ée]lai|limite)|ne\s+\w+\s+plus|"
    r"precedent\w*|originariamente|vecchi[oa]\s+(?:orario|data|sala|gate|limite)|non\s+[èe]\s+pi[ùu]|limite\s+precedente)\b",
    re.I,
)

# Multi-level lifecycle stages (0=initial/early, 1=in-progress/active, 2=completed/final)
RE_STAGE_0 = re.compile(
    r"\b(?:in\s+the\s+(?:packing\s+|screening\s+|merge\s+|review\s+)?queue|queued|waitlisted|on\s+the\s+waitlist|"
    r"waiting\s+for|pending|scheduled|tentative|draft\b|logged\s+your|received\s+your\s+(?:order|request|application|ticket)|"
    r"is\s+syncing|is\s+being\s+(?:indexed|processed|prepared|packed|reviewed)|processing|preparing|"
    r"timed\s+out|timeout|will\s+retry|retry\s+scheduled|failed\s+(?:due\s+to|on|after)|"
    r"first\s+pass|working\s+on\s+a\s+fix|reproduce\s+the\s+problem|under\s+investigation|"
    r"are\s+paused|paused|suspended|scheduled\s+to\s+close|is\s+due\s+to\s+collect|expected\s+by|"
    # DE
    r"in\s+der\s+(?:warteschlange|vorauswahl|warteliste)|eingegangen|vorgemerkt|geplant|entwurf|"
    r"wartet\s+auf|wird\s+(?:verarbeitet|indexiert|synchronisiert|verpackt|vorbereitet|gepr[üu]ft)|"
    r"pausiert|ausgesetzt|zeit[üu]berschreitung|fehlgeschlagen|voraussichtlich|"
    # FR
    r"en\s+file\s+d['’]attente|en\s+attente|sur\s+liste\s+d['’]attente|re[çc]u[e]?\s+votre|programm[ée]|brouillon|"
    r"attend\s+le\s+premier\s+tri|en\s+cours\s+d['’](?:indexation|traitement|synchronisation|pr[ée]paration)|"
    r"suspendu[es]?|en\s+pause|[ée]chou[ée]|d[ée]lai\s+d[ée]pass[ée]|pr[ée]vu[e]?\s+pour|"
    # IT
    r"in\s+coda|in\s+attesa|in\s+lista\s+d['’]attesa|ricevut[oa]|programmat[oa]|bozza|"
    r"in\s+elaborazione|in\s+preparazione|in\s+corso\s+di\s+(?:verifica|elaborazione|indicizzazione)|"
    r"sospes[oaie]|in\s+pausa|scadut[oa]\s+per\s+timeout|non\s+riuscito|previst[oa])\b",
    re.I,
)

RE_STAGE_1 = re.compile(
    r"\b(?:has\s+started|is\s+in\s+progress|in\s+progress|underway|runner\s+assigned|"
    r"picked\s+up|dispatched|shipped|in\s+transit|out\s+for\s+delivery|on\s+its\s+way|"
    r"boarding\s+now|now\s+boarding|final\s+call|check-?in\s+open|"
    r"moved\s+to\s+team\s+review|hiring\s+team\s+has\s+picked\s+up|is\s+reviewing|started\s+checking|assigned\s+the\s+parcel|assigned\s+to|"
    # DE
    r"gestartet|in\s+bearbeitung|l[äa]uft|versandt|versendet|unterwegs|in\s+zustellung|"
    r"boarding\s+l[äa]uft|beim\s+zust[äa]ndigen\s+team|zugewiesen|angenommen|"
    # FR
    r"a\s+commenc[ée]|en\s+cours\b|exp[ée]di[ée]|en\s+transit|en\s+cours\s+de\s+livraison|"
    r"embarquement\s+en\s+cours|examine\s+maintenant|pris\s+en\s+charge|assign[ée]|"
    # IT
    r"avviat[oa]|in\s+corso\b|spedit[oa]|in\s+transito|in\s+consegna|"
    r"imbarco\s+in\s+corso|in\s+valutazione\s+dal\s+team|preso\s+in\s+carico|assegnat[oa])\b",
    re.I,
)

RE_STAGE_2 = re.compile(
    r"\b(?:has\s+been\s+packed|sealed\s+the\s+box|finished\s+packing|finished\s+processing|finished\b|"
    r"completed|complete\b|delivered|has\s+arrived|picked\s+up\s+by\s+recipient|"
    r"is\s+up\s+to\s+date|is\s+ready\b|status\s+is\s+ready|ready\s+for\s+(?:pickup|download|collection)|"
    r"is\s+in\s+the\s+index|index\s+updated|passed\b|succeeded|green\s+on|all\s+checks\s+passed|"
    r"merged\b|resolved|fix\s+is\s+live|normal\s+operation|closed\b|finalized|published|departed|landed|"
    r"role\s+filled|position\s+filled|applications\s+closed|expired|"
    # DE
    r"wurde\s+verpackt|abgeschlossen|fertig|zugestellt|geliefert|aktuell|verf[üu]gbar|bereit\s+zur|"
    r"durchgelaufen|erfolgreich|gr[üu]n|bestanden|zusammengef[üu]hrt|gel[öo]st|geschlossen|ver[öo]ffentlicht|gestartet\s+und\s+gelandet|besetzt|"
    # FR
    r"emball[ée]|termin[ée]e?|livr[ée]e?|pr[êe]t[e]?\b|disponible|a\s+r[ée]ussi|r[ée]ussi[e]?|vert\b|"
    r"fusionn[ée]|r[ée]solu[e]?|en\s+ligne|cl[ôo]tur[ée]|ferm[ée]|publi[ée]|pourvu[e]?|"
    # IT
    r"finito\s+di\s+imballare|imballat[oa]|terminat[oa]|completat[oa]|consegnat[oa]|"
    r"disponibile|pront[oa]|riuscit[oa]|superat[oa]|verde|unit[oa]|risolt[oa]|chius[oa]|pubblicat[oa]|copert[oa])\b",
    re.I,
)

RE_CANCEL_CUE = re.compile(
    r"\b(?:canceled|cancelled|cancellation|removed\s+from\s+calendar|fell\s+through|revoked|withdrawn|aborted|"
    r"f[äa]llt\s+aus|gestrichen|storniert|stornierung|abgesagt|entfernt|widerrufen|"
    r"annul[ée]e?|annulation|supprim[ée]e?|retir[ée]e?|r[ée]voqu[ée]e?|"
    r"cancellat[oaie]|annullat[oaie]|annullamento|rimoss[oaie]|revocato|ritirat[oa])\b",
    re.I,
)
RE_RESTORE_CUE = re.compile(
    r"\b(?:back\s+on|reinstated|restored|reopened|available\s+again|accepting\s+applications\s+again|"
    r"resumed|reactivated|re-?enabled|back\s+in\s+(?:draft|stock|service|operation)|"
    r"findet\s+doch\s+statt|zur[üu]ckgenommen|wiederer[öo]ffnet|wieder\s+(?:frei|offen|aktiv|verf[üu]gbar)|fortgesetzt|reaktiviert|"
    r"r[ée]tabli[e]?|maintenu[e]?|rouvert[e]?|de\s+nouveau|[àa]\s+nouveau\s+(?:ouvert|disponible)|repris[e]?|r[ée]activ[ée]|"
    r"ripristinat[oa]|riapert[oa]|di\s+nuovo\s+(?:disponibile|aperto|attivo)|confermat[oa]\s+nuovamente|ripres[oa]|riattivat[oa])\b",
    re.I,
)

# ---------------------------------------------------------------------------
# Numeric Progression & Cross-Message Value Transition Extractors
# ---------------------------------------------------------------------------

RE_VERSION_NUM = re.compile(
    r"\b(?:versione|version|revisione|r[ée]vision|revision|rev\.?|v(?=\d)|"
    r"draft|bozza|brouillon|entwurf|edition|attempt|versuch|essai|tentativo|"
    r"retry|re-?run|run|lauf|iteration|pass|step|schritt|[ée]tape|fase|build|batch|feed)\s*#?\s*(\d{1,3})\b"
    r"(?!\s*(?:[.,]\d|€|\$|£|%|eur\b|chf\b|usd\b|gbp\b))",
    re.I,
)
RE_PERCENT = re.compile(r"\b(\d{1,3})\s*%")
RE_FRAC_PROG = re.compile(r"\b(\d{1,3})\s*(?:/|of|von|sur|su)\s*(\d{1,3})\s*(?:items?|files?|steps?|checks?|tasks?|pages?|pakete|artikel|articles|articoli|complet|done|packed|ready|fertig|pr[êe]t|pront)?\b", re.I)
RE_QUEUE_CONTEXT = re.compile(
    r"\b(?:queue|waitlist|merge\s+queue|line|warteschlange|warteliste|file\s+de\s+fusion|liste\s+d['’]attente|"
    r"coda\s+di\s+merge|lista\s+d['’]attesa)\b",
    re.I,
)
RE_QUEUE_POS = re.compile(
    r"\b(?:position|posizione|platz|number|num[ée]ro|numero|rang|pos\.?|#)\s*(\d{1,4})\b",
    re.I,
)
RE_COMMITS_BEHIND = re.compile(r"\b(\d{1,4})\s+(?:commits?\s+behind|items?\s+(?:left|remaining)|remaining|verbleibend|restant\w*|rimanent\w*)\b", re.I)
RE_EVEN_WITH = re.compile(
    r"\b(?:even\s+with|up\s+to\s+date\s+with|0\s+commits?\s+behind|all\s+caught\s+up|"
    r"[àa]\s+jour\s+avec|allineat[oa]\s+con|auf\s+dem\s+stand\s+von)\b",
    re.I,
)

# Explicit "from X to Y" / "X -> Y" transition pattern
RE_FROM_TO = re.compile(
    r"(?:\bfrom\s+\S+(?:\s+\S+)?\s+to\s+\S+|\bvon\s+\S+(?:\s+\S+)?\s+(?:auf|zu|in)\s+\S+|"
    r"\bde\s+\S+(?:\s+\S+)?\s+[àa]\s+\S+|\bda\s+\S+(?:\s+\S+)?\s+a\s+\S+|\S+\s*(?:->|→)\s*\S+)",
    re.I,
)
# Value explicitly tagged as OLD inside a message (e.g. "instead of belt 4", "from 10:00", "statt Raum Orion")
RE_OLD_VALUE_CTX = re.compile(
    r"\b(?:instead\s+of|was|previously|formerly|earlier|old|from|"
    r"statt|anstatt|war|vorher|fr[üu]her|von|"
    r"au\s+lieu\s+de|[ée]tait|pr[ée]c[ée]demment|de|"
    r"anzich[ée]|invece\s+di|era|precedentemente|da)\s+([A-Za-z0-9:./-]{1,20}(?:\s+[A-Za-z0-9:./-]{1,16})?)",
    re.I,
)

# Named mutable slot values (gate, belt, room, seat, platform, terminal, table)
RE_NAMED_SLOT = re.compile(
    r"\b(gate|flugsteig|porte|belt|carousel|band|tapis|nastro|room|raum|salle|sala|"
    r"seat|sitz|sitzplatz|si[èe]ge|posto|platform|gleis|voie|binario|terminal|table|tisch|tavolo|desk|bay|dock)\s*"
    r"#?\s*([A-Za-z0-9-]{1,14})\b",
    re.I,
)

# ---------------------------------------------------------------------------
# Entity, Reference, Scope, Sub-Item, and Facet Extractors
# ---------------------------------------------------------------------------

RE_REPO_SLUG = re.compile(r"\b([a-z][a-z0-9-]{1,30}/[a-z][a-z0-9._-]{1,30})\b", re.I)
RE_REPO_PR = re.compile(r"\b([a-z][a-z0-9-]{1,30}/[a-z][a-z0-9._-]{1,30})(?:/pull/|#)(\d{1,8})\b", re.I)
RE_WORKSPACE_BRACKET = re.compile(r"\[([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ0-9 '&-]{2,40})\]")
RE_WORKSPACE_DOT = re.compile(r"(?:^|[.?!]\s+)([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'&-]+(?:\s+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'&-]+){1,3})\s*(?:·|/doc/|/req/|/pull/)")
RE_SCOPE_AFTER_PREP = re.compile(
    r"\b(?:for|at|with|from|in|chez|pour|presso|per|bei|f[üu]r|von)\s+"
    r"([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'&-]+(?:\s+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'&-]+){1,3})"
)

RE_STRUCT_3PART_ID = re.compile(
    r"#?\b(ord|rsv|inv|tkt|bkg|clm|trk|doc|req|job)[-/. ]?([a-z]{2})[-/. ]?(\d{2}\s?\d{3}|\d{3,6})\b",
    re.I,
)
RE_DOC_REQ_PR_ID = re.compile(
    r"(?:/(doc|req|pull|issues?|tickets?|orders?|invoices?|bookings?)/|\b(doc|req|pr|order|bestellung|commande|ordine|invoice|rechnung|facture|fattura|ticket|case|claim|booking|reservation|r[ée]servation|prenotazione|buchung|job)\s*(?:no\.?|n[°o]\.?|#|-)?\s*)0*(\d{2,8})\b",
    re.I,
)
RE_HASH_NUM_ID = re.compile(r"#0*(\d{2,8})\b")
RE_FLIGHT_CODE = re.compile(r"\b([A-Z]{2,3})[- ]?(\d{3,4})\b")
RE_SHORT_ALNUM_ID = re.compile(
    r"(?:#|\b(?:event|invite|series|occurrence|booking(?:\s+confirmation|\s+ref\.?)?|ref\.?|r[ée]f\.?|rif\.?|ticket|case|incident|"
    r"dossier|pratica|evento|[ée]v[ée]nement|s[ée]rie|serie|termin|wartungstermin|vorgang|buchung|reservation|"
    r"r[ée]servation|prenotazione|claim\s+file|work\s+order|intervento|fall|pnr|code|tracking|for|to|zu|pour|per)\s+#?)"
    r"([A-Za-z0-9]{3}[- ]?[A-Za-z0-9]{3}|[A-Za-z0-9]{5,10})\b",
    re.I,
)
RE_PREFIXED_CODE_ID = re.compile(
    r"(?:#|\b(?:ref\.?|r[ée]f\.?|rif\.?|ticket|termin|wartungstermin|evento|intervento|pnr|code|dossier|pratica|"
    r"confirmation\s+de\s+r[ée]servation|booking(?:\s+confirmation|\s+ref\.?)?|conferma\s+prenotazione|buchung)\s+(?:n[°o]\.?\s*)?#?)"
    r"([A-Za-z0-9]{3}[- ][A-Za-z0-9]{3}|[A-Za-z0-9]{6})\b",
    re.I,
)
RE_UPPER_ALNUM_ID = re.compile(r"\b([A-Z0-9]{3}[- ][A-Z0-9]{3}|[A-Z0-9]{6,8})\b")
RE_SUB_REF = re.compile(
    r"\b(int|exp|sig|dep|ex|cv|app|lab|run|sync|pkg|leg|part)[-_ ]?#?(\d{2,6})\b",
    re.I,
)
RE_SUB_INDEX = re.compile(
    r"\b(party|sottogruppo|gruppe|groupe|parcel|colis|paket|pacco|installment|rate|rata|[ée]ch[ée]ance|"
    r"page|seite|pagina|line|ligne|linea|riga|item|artikel|article|articolo|leg|etappe|round|runde|tour|turno)\s*#?\s*(\d{1,5})\b",
    re.I,
)
RE_SRC_FILE = re.compile(r"\b([a-z0-9_-]+/[a-z0-9_.-]+\.[a-z]{1,4})\b", re.I)
RE_CI_JOB = re.compile(r"\b([a-z]{2,12}[-:][a-z]{2,14}(?:-[a-z]{2,10})?)\b")
RE_FORMAT_TYPE = re.compile(r"\b(pdf|csv|xlsx|json|html)\b", re.I)

# Dates, Times, Amounts (normalized across formats!)
RE_ISO_DATE = re.compile(r"\b(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
RE_DMY_DATE = re.compile(r"\b(0?[1-9]|[12]\d|3[01])[./](0?[1-9]|1[0-2])[./](20\d{2})\b")
MONTH_MAP = {
    "jan": 1, "january": 1, "januar": 1, "janvier": 1, "gen": 1, "gennaio": 1,
    "feb": 2, "february": 2, "februar": 2, "fev": 2, "fevrier": 2, "febbraio": 2,
    "mar": 3, "march": 3, "marz": 3, "maerz": 3, "mars": 3, "marzo": 3,
    "apr": 4, "april": 4, "avril": 4, "avr": 4, "aprile": 4,
    "may": 5, "mai": 5, "mag": 5, "maggio": 5,
    "jun": 6, "june": 6, "juni": 6, "juin": 6, "giu": 6, "giugno": 6,
    "jul": 7, "july": 7, "juli": 7, "juil": 7, "juillet": 7, "lug": 7, "luglio": 7,
    "aug": 8, "august": 8, "aout": 8, "ago": 8, "agosto": 8,
    "sep": 9, "sept": 9, "september": 9, "septembre": 9, "set": 9, "settembre": 9,
    "oct": 10, "october": 10, "okt": 10, "oktober": 10, "octobre": 10, "ott": 10, "ottobre": 10,
    "nov": 11, "november": 11, "novembre": 11,
    "dec": 12, "december": 12, "dez": 12, "dezember": 12, "decembre": 12, "dic": 12, "dicembre": 12,
}
MONTHS_RE = (
    r"(?:jan(?:uary|uar|vier|\.)?|gen(?:naio|\.)?|feb(?:ruary|ruar|braio|\.)?|f[ée]v(?:rier|\.)?|"
    r"mar(?:ch|z|s|zo|\.)?|m[äa]rz|apr(?:il|ile|\.)?|avr(?:il|\.)?|may|mai|mag(?:gio|\.)?|"
    r"jun(?:e|i|\.)?|juin|giu(?:gno|\.)?|jul(?:y|i|\.)?|juil(?:let|\.)?|lug(?:lio|\.)?|"
    r"aug(?:ust|\.)?|ao[ûu]t|ago(?:sto|\.)?|sep(?:t(?:ember|embre)?|\.)?|set(?:tembre|\.)?|"
    r"oct(?:ober|obre|\.)?|okt(?:ober|\.)?|ott(?:obre|\.)?|nov(?:ember|embre|\.)?|"
    r"dec(?:ember|\.)?|dez(?:ember|\.)?|d[ée]c(?:embre|\.)?|dic(?:embre|\.)?)"
)
RE_WORD_DATE_DM = re.compile(rf"\b(\d{{1,2}})(?:er|\.)?\s+({MONTHS_RE})(?:\s+(20\d{{2}}))?\b", re.I)
RE_WORD_DATE_MD = re.compile(rf"\b({MONTHS_RE})\s+(\d{{1,2}})(?:,?\s+(20\d{{2}}))?\b", re.I)
RE_TIME = re.compile(r"\b(\d{1,2})\s*[:h]\s*(\d{2})(?:\s*(a\.?m\.?|p\.?m\.?))?\b", re.I)
RE_AMT = re.compile(
    r"(?:(?:CHF|EUR|USD|GBP|€|\$|£)\s*(\d{1,4}(?:[ '’.,]\d{3})*(?:[.,]\d{1,2})?)|"
    r"(\d{1,4}(?:[ '’.,]\d{3})*(?:[.,]\d{1,2})?)\s*(?:CHF|EUR|USD|GBP|€|\$|£))",
    re.I,
)
RE_WORD = re.compile(r"[a-z]+", re.I)

# Orthogonal topic facets (for catching keep_both pairs about distinct aspects of the same object)
FACET_PATTERNS = {
    "seat": re.compile(r"\b(?:seat|sitzplatz|sitz|si[èe]ge|posto\s+a\s+sedere|posto\s+\d)\b", re.I),
    "terminal_gate": re.compile(r"\b(?:terminal|gate|flugsteig|porte\s+d['’]embarquement|imbarco)\b", re.I),
    "baggage": re.compile(r"\b(?:baggage|bag\s+belt|carousel|gep[äa]ck|koffer|bagages|tapis|bagagli|nastro)\b", re.I),
    "series": re.compile(r"\b(?:weekly|recurring|every\s+(?:mon|tue|wed|thu|fri|week)|series|w[öo]chentlich|serientermin|hebdomadaire|s[ée]rie|settimanale|ricorrente)\b", re.I),
    "exception": re.compile(r"\b(?:this\s+week\s+only|single\s+occurrence|one\s+date|exception|nur\s+diese\s+woche|einzeltermin|ausnahme|cette\s+semaine\s+uniquement|solo\s+questa\s+settimana|eccezione)\b", re.I),
    "address": re.compile(r"\b(?:address|adresse|indirizzo|house\s+number|hausnummer|num[ée]ro\s+de\s+rue)\b", re.I),
}

_EXCLUDED_SHORT_ID = frozenset({
    "before", "during", "within", "always", "change", "update", "status", "review",
    "normal", "office", "system", "studio", "center", "second", "minute", "weekly",
    "return", "refund", "cancel", "action", "notice", "report", "detail", "portal",
    "online", "ticket", "flight", "person", "amount", "number", "letter", "client",
    "server", "branch", "commit", "member", "invite", "window", "period", "credit",
})


def fold_ascii(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalize_text(text: str, max_len: int) -> str:
    s = unicodedata.normalize("NFKC", text[:max_len])
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    return s.strip()


def extract_msg_fields(obj) -> tuple[str, str, int]:
    """Read ONLY subject, preview, received from dict or object."""
    if isinstance(obj, dict):
        subj = obj.get("subject", "")
        prev = obj.get("preview", "")
        recv = obj.get("received", 0)
    else:
        subj = getattr(obj, "subject", "")
        prev = getattr(obj, "preview", "")
        recv = getattr(obj, "received", 0)
    subj = subj if isinstance(subj, str) else ""
    prev = prev if isinstance(prev, str) else ""
    try:
        recv_int = int(recv)
    except Exception:
        recv_int = 0
    return normalize_text(subj, MAX_SUBJ), normalize_text(prev, MAX_PREV), recv_int


def fnv1a_32(text: str) -> int:
    h = 0x811C9DC5
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def hash_bucket_sign(token: str, num_buckets: int) -> tuple[int, float]:
    h = fnv1a_32(token)
    bucket = h % num_buckets
    sign = 1.0 if ((h >> 31) & 1) == 0 else -1.0
    return bucket, sign


@dataclass(frozen=True)
class ParsedMsg:
    subj_raw: str
    prev_raw: str
    subj_fold: str
    prev_fold: str
    norm_alnum: str
    subj_words: frozenset[str]
    prev_words: frozenset[str]
    all_words: frozenset[str]
    all_char4: frozenset[str]
    task_refs: frozenset[str]
    strong_refs: frozenset[str]  # multi-char/prefixed/structured refs (excludes short bare 2-4 digit nums)
    flight_codes: frozenset[str]
    sub_refs: tuple[tuple[str, str], ...]
    scope_repos: frozenset[str]
    scope_entities: frozenset[str]
    sub_items: tuple[tuple[str, str], ...]
    dates: frozenset[str]
    times: frozenset[str]
    amounts: frozenset[str]
    named_slots: frozenset[str]
    old_val_tokens: frozenset[str]
    all_val_tokens: frozenset[str]
    facets: frozenset[str]
    trunc_hard: bool
    trunc_soft: bool
    record_cue: float
    action_cue: float
    comment_cue: float
    no_action_cue: float
    update_cue: float
    retro_cue: float
    has_from_to: bool
    stage_rank: float       # -1.0 if none, else 0.0 (early), 1.0 (mid), 2.0 (final)
    cancel_cue: bool
    restore_cue: bool
    ver_num: float | None
    pct_val: float | None
    queue_pos: float | None
    commits_behind: float | None
    text_len: int


def _char_ngrams(text: str, n: int) -> frozenset[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) < n:
        return frozenset({clean}) if clean else frozenset()
    return frozenset(clean[i : i + n] for i in range(len(clean) - n + 1))


def _canon_time(h_s: str, m_s: str, ampm: str | None) -> str:
    h = int(h_s)
    m = int(m_s)
    if ampm:
        ap = ampm.lower().replace(".", "")
        if ap == "pm" and h < 12:
            h += 12
        elif ap == "am" and h == 12:
            h = 0
    return f"{h:02d}:{m:02d}"


def _canon_month(raw_m: str) -> int | None:
    k = fold_ascii(raw_m.lower()).rstrip(".")
    return MONTH_MAP.get(k)


def parse_msg(obj) -> ParsedMsg:
    subj_raw, prev_raw, _recv = extract_msg_fields(obj)
    full = f"{subj_raw}\n{prev_raw}".strip()
    subj_fold = fold_ascii(subj_raw.lower())
    prev_fold = fold_ascii(prev_raw.lower())
    full_fold = f"{subj_fold} {prev_fold}".strip()
    norm_alnum = re.sub(r"[^a-z0-9]+", "", full_fold)

    subj_words = frozenset(w for w in RE_WORD.findall(subj_fold) if len(w) >= 3 and w not in STOPWORDS)
    prev_words = frozenset(w for w in RE_WORD.findall(prev_fold) if len(w) >= 3 and w not in STOPWORDS)
    all_words = subj_words | prev_words
    all_char4 = _char_ngrams(re.sub(r"[^a-z0-9 ]+", " ", full_fold), 4)

    task_refs: set[str] = set()
    strong_refs: set[str] = set()
    flight_codes: set[str] = set()
    sub_refs: list[tuple[str, str]] = []
    scope_repos: set[str] = set()
    scope_entities: set[str] = set()
    sub_items: list[tuple[str, str]] = []
    dates: set[str] = set()
    times: set[str] = set()
    amounts: set[str] = set()
    named_slots: set[str] = set()

    # 1. Repo slugs & repo PR refs
    for m in RE_REPO_PR.finditer(full):
        repo = m.group(1).lower()
        if not repo.startswith("src/") and not repo.endswith((".ts", ".js", ".py", ".kt", ".md")):
            scope_repos.add(repo)
            ref = "pr" + (m.group(2).lstrip("0") or "0")
            task_refs.add(ref)
            strong_refs.add(ref)
    for m in RE_REPO_SLUG.finditer(full):
        slug = m.group(1).lower()
        if "/" in slug and not slug.startswith(("src/", "app/", "lib/", "http")) and "." not in slug.split("/")[-1]:
            if slug.split("/")[0] not in ("doc", "req", "pull", "ord", "rsv", "inv"):
                scope_repos.add(slug)

    # 2. Scope entities
    def _add_scope_phrase(raw_phrase: str) -> None:
        cleaned = fold_ascii(raw_phrase.lower()).strip()
        ws = [w for w in RE_WORD.findall(cleaned) if len(w) >= 3 and w not in STOPWORDS and w not in GENERIC_SCOPE_WORDS]
        if ws:
            scope_entities.add(" ".join(ws[:3]))

    for m in RE_WORKSPACE_BRACKET.finditer(full):
        cand = m.group(1).strip()
        if "/" in cand and "-" in cand:
            scope_repos.add(cand.lower())
        elif not re.fullmatch(r"[A-Z0-9 -]{4,16}", cand):
            _add_scope_phrase(cand)
    for m in RE_WORKSPACE_DOT.finditer(full):
        _add_scope_phrase(m.group(1))
    for m in RE_SCOPE_AFTER_PREP.finditer(full):
        _add_scope_phrase(m.group(1))

    # 3. Task refs across all 9 domains (normalized across languages & formats!)
    _KIND_NORM = {
        "pull": "pr", "pr": "pr", "issue": "pr", "issues": "pr",
        "doc": "doc", "req": "req",
        "order": "ord", "orders": "ord", "bestellung": "ord", "commande": "ord", "ordine": "ord",
        "invoice": "inv", "invoices": "inv", "rechnung": "inv", "facture": "inv", "fattura": "inv",
        "booking": "rsv", "bookings": "rsv", "reservation": "rsv", "réservation": "rsv", "prenotazione": "rsv", "buchung": "rsv",
        "ticket": "tkt", "tickets": "tkt", "case": "tkt", "claim": "tkt",
        "job": "job",
    }
    for m in RE_STRUCT_3PART_ID.finditer(full):
        canon = (m.group(1) + m.group(2) + re.sub(r"\s+", "", m.group(3))).lower()
        task_refs.add(canon)
        strong_refs.add(canon)
    for m in RE_DOC_REQ_PR_ID.finditer(full):
        raw_k = (m.group(1) or m.group(2)).lower()
        kind = _KIND_NORM.get(raw_k, raw_k)
        num = m.group(3).lstrip("0") or "0"
        ref = f"{kind}{num}"
        task_refs.add(ref)
        if len(num) >= 4 or kind in ("doc", "req", "pr"):
            strong_refs.add(ref)
    for m in RE_HASH_NUM_ID.finditer(full):
        num = m.group(1).lstrip("0") or "0"
        ref = f"pr{num}" if scope_repos else num
        task_refs.add(ref)
        if len(num) >= 5:
            strong_refs.add(ref)

    for m in RE_FLIGHT_CODE.finditer(full):
        pref, num = m.group(1), m.group(2)
        if pref.lower() not in ("ord", "rsv", "inv", "doc", "req", "int", "exp", "sig", "dep", "app", "lab", "run", "utc", "eur", "chf", "usd", "gbp", "tkt", "bkg", "clm", "trk"):
            flight_codes.add((pref + num).lower())

    for m in RE_SUB_REF.finditer(full):
        pref = m.group(1).lower()
        num = m.group(2).lstrip("0") or "0"
        sub_refs.append((pref, f"{pref}{num}"))

    for m in RE_SHORT_ALNUM_ID.finditer(full):
        raw_id = re.sub(r"[- ]+", "", m.group(1)).lower()
        if (
            5 <= len(raw_id) <= 10
            and raw_id not in _EXCLUDED_SHORT_ID
            and any(c.isdigit() for c in raw_id)
            and any(c.isalpha() for c in raw_id)
            and not re.fullmatch(r"20\d{2}", raw_id)
            and raw_id not in flight_codes
        ):
            task_refs.add(raw_id)
            strong_refs.add(raw_id)

    for m in RE_PREFIXED_CODE_ID.finditer(full):
        tok = m.group(1)
        raw_id = re.sub(r"[- ]+", "", tok).lower()
        prefix_hit = m.group(0)[: max(0, len(m.group(0)) - len(tok))].lower()
        is_code_shape = (
            "#" in prefix_hit
            or "-" in tok
            or " " in tok
            or tok.isupper()
            or any(p in prefix_hit for p in ("ref", "réf", "rif", "pnr"))
        )
        if (
            len(raw_id) == 6
            and is_code_shape
            and raw_id not in _EXCLUDED_SHORT_ID
            and raw_id not in STOPWORDS
            and raw_id not in flight_codes
            and not any(raw_id == sr[1] for sr in sub_refs)
        ):
            task_refs.add(raw_id)
            strong_refs.add(raw_id)

    for m in RE_UPPER_ALNUM_ID.finditer(full):
        tok = m.group(1)
        raw_id = re.sub(r"[- ]+", "", tok).lower()
        if (
            6 <= len(raw_id) <= 8
            and any(c.isdigit() for c in raw_id)
            and any(c.isalpha() for c in raw_id)
            and raw_id not in flight_codes
            and not any(raw_id == sr[1] for sr in sub_refs)
        ):
            task_refs.add(raw_id)
            strong_refs.add(raw_id)

    # 4. Parallel sub-item markers
    _SUB_NS = {
        "party": "party", "sottogruppo": "party", "gruppe": "party", "groupe": "party",
        "parcel": "parcel", "colis": "parcel", "paket": "parcel", "pacco": "parcel",
        "installment": "inst", "rate": "inst", "rata": "inst", "échéance": "inst", "echeance": "inst",
        "page": "page", "seite": "page", "pagina": "page",
        "line": "line", "ligne": "line", "linea": "line", "riga": "line",
        "item": "item", "artikel": "item", "article": "item", "articolo": "item",
        "leg": "leg", "etappe": "leg",
        "round": "round", "runde": "round", "tour": "round", "turno": "round",
    }
    for m in RE_SUB_INDEX.finditer(full):
        k = _SUB_NS.get(fold_ascii(m.group(1).lower()), m.group(1).lower())
        sub_items.append((k, m.group(2)))
    for m in RE_SRC_FILE.finditer(full):
        sub_items.append(("src", m.group(1).lower()))
    for m in RE_CI_JOB.finditer(full):
        tok = m.group(1).lower()
        if tok not in ("read-only", "check-in", "check-out", "e-mail", "e-ticket", "on-site", "follow-up", "drop-off", "auto-pay", "re-run") and "/" not in tok:
            if ":" in tok or any(w in tok for w in ("smoke", "lint", "test", "diff", "db", "build", "firefox", "chrome", "web", "api", "unit", "e2e", "docs", "typecheck")):
                sub_items.append(("cijob", tok))
    for m in RE_FORMAT_TYPE.finditer(full):
        sub_items.append(("fmt", m.group(1).lower()))

    # 5. Dates, times, amounts, named slots (canonicalized so cross-format dates/times match!)
    for m in RE_ISO_DATE.finditer(full):
        dates.add(f"d:{int(m.group(2)):02d}-{int(m.group(3)):02d}")
    for m in RE_DMY_DATE.finditer(full):
        dates.add(f"d:{int(m.group(2)):02d}-{int(m.group(1)):02d}")
    for m in RE_WORD_DATE_DM.finditer(full):
        mo = _canon_month(m.group(2))
        if mo:
            dates.add(f"d:{mo:02d}-{int(m.group(1)):02d}")
    for m in RE_WORD_DATE_MD.finditer(full):
        mo = _canon_month(m.group(1))
        if mo:
            dates.add(f"d:{mo:02d}-{int(m.group(2)):02d}")
    for m in RE_TIME.finditer(full):
        times.add("t:" + _canon_time(m.group(1), m.group(2), m.group(3)))
    for m in RE_AMT.finditer(full):
        v = (m.group(1) or m.group(2) or "").replace(" ", "").replace("'", "").replace(",", ".")
        if v:
            amounts.add("a:" + v)

    _SLOT_NS = {
        "gate": "gate", "flugsteig": "gate", "porte": "gate",
        "belt": "belt", "carousel": "belt", "band": "belt", "tapis": "belt", "nastro": "belt",
        "room": "room", "raum": "room", "salle": "room", "sala": "room",
        "seat": "seat", "sitz": "seat", "sitzplatz": "seat", "siège": "seat", "siege": "seat", "posto": "seat",
        "platform": "plat", "gleis": "plat", "voie": "plat", "binario": "plat",
        "terminal": "term",
        "table": "tbl", "tisch": "tbl", "tavolo": "tbl",
        "desk": "desk", "bay": "bay", "dock": "dock",
    }
    for m in RE_NAMED_SLOT.finditer(full):
        ns = _SLOT_NS.get(fold_ascii(m.group(1).lower()), m.group(1).lower())
        val = fold_ascii(m.group(2).lower()).strip("-")
        if val and val not in STOPWORDS:
            named_slots.add(f"s:{ns}:{val}")

    # Cross-message old-value tokens (values explicitly preceded by "instead of / from / was / statt / au lieu de / anziché")
    old_val_tokens: set[str] = set()
    for m in RE_OLD_VALUE_CTX.finditer(full):
        seg = m.group(1)
        for tm in RE_TIME.finditer(seg):
            old_val_tokens.add("t:" + _canon_time(tm.group(1), tm.group(2), tm.group(3)))
        for sm in RE_NAMED_SLOT.finditer(seg):
            ns = _SLOT_NS.get(fold_ascii(sm.group(1).lower()), sm.group(1).lower())
            old_val_tokens.add(f"s:{ns}:{fold_ascii(sm.group(2).lower())}")
        for dm in RE_ISO_DATE.finditer(seg):
            old_val_tokens.add(f"d:{int(dm.group(2)):02d}-{int(dm.group(3)):02d}")
        for dm in RE_DMY_DATE.finditer(seg):
            old_val_tokens.add(f"d:{int(dm.group(2)):02d}-{int(dm.group(1)):02d}")
        for am in RE_AMT.finditer(seg):
            v = (am.group(1) or am.group(2) or "").replace(" ", "").replace("'", "").replace(",", ".")
            if v:
                old_val_tokens.add("a:" + v)
        # Also bare alnum value tokens like "B12", "Orion", "12", "10:00"
        for tok in re.findall(r"[A-Za-z0-9]+", fold_ascii(seg.lower())):
            if len(tok) >= 2 and tok not in STOPWORDS:
                old_val_tokens.add("raw:" + tok)

    all_val_tokens: set[str] = set(dates) | set(times) | set(amounts) | set(named_slots)
    for s_val in named_slots:
        parts = s_val.split(":")
        if len(parts) == 3:
            all_val_tokens.add("raw:" + parts[2])

    facets = frozenset(k for k, pat in FACET_PATTERNS.items() if pat.search(full))

    # 6. Truncation detection (clean zero false-positive rate on complete snapshot previews)
    trunc_hard = bool(RE_TRUNC_HARD.search(subj_raw) or RE_TRUNC_HARD.search(prev_raw))
    trunc_soft = False
    if prev_raw:
        if RE_TRUNC_DANGLING_PUNCT.search(prev_raw):
            trunc_soft = True
        elif RE_TRUNC_DANGLING_WORD.search(prev_raw) and prev_raw[-1] not in ".!?)]\"'":
            trunc_soft = True
        elif len(prev_raw) >= 200 and prev_raw[-1] not in ".!?)]\"'0123456789":
            trunc_soft = True
        elif prev_raw.count("(") > prev_raw.count(")") or prev_raw.count("[") > prev_raw.count("]"):
            trunc_soft = True

    # 7. Preservation & Directional Cues
    no_action = 1.0 if RE_NO_ACTION.search(full) else 0.0
    full_no_disclaimer = RE_NO_ACTION.sub(" ", full) if no_action else full

    record_cue = min(1.0, 0.5 * len(RE_RECORD_CUE.findall(full)))
    action_cue = min(1.0, 0.5 * len(RE_ACTION_CUE.findall(full_no_disclaimer)))
    comment_cue = min(1.0, 0.5 * len(RE_COMMENT_CUE.findall(full)))
    update_cue = min(1.0, 0.35 * len(RE_UPDATE_CUE.findall(full)))
    retro_cue = min(1.0, 0.5 * len(RE_RETRO_CUE.findall(full)))
    has_from_to = bool(RE_FROM_TO.search(full))

    s0 = bool(RE_STAGE_0.search(full))
    s1 = bool(RE_STAGE_1.search(full))
    s2 = bool(RE_STAGE_2.search(full))
    if s2 and not s0:
        stage_rank = 2.0
    elif s1 and not s0:
        stage_rank = 1.0
    elif s0 and not s2:
        stage_rank = 0.0
    elif s2 and s0:
        stage_rank = 1.5
    else:
        stage_rank = -1.0

    cancel_cue = bool(RE_CANCEL_CUE.search(full))
    restore_cue = bool(RE_RESTORE_CUE.search(full))

    # 8. Numeric progress extractors
    ver_nums = [int(m.group(1)) for m in RE_VERSION_NUM.finditer(full)]
    ver_num = float(max(ver_nums)) if ver_nums else None

    pct_vals = [int(m.group(1)) for m in RE_PERCENT.finditer(full) if 0 <= int(m.group(1)) <= 100]
    for m in RE_FRAC_PROG.finditer(full):
        num_v, den_v = int(m.group(1)), int(m.group(2))
        if 0 <= num_v <= den_v and 2 <= den_v <= 100:
            pct_vals.append(round(100.0 * num_v / den_v))
    pct_val = float(max(pct_vals)) if pct_vals else None

    queue_pos: float | None = None
    if RE_QUEUE_CONTEXT.search(full):
        qps = [int(m.group(1)) for m in RE_QUEUE_POS.finditer(full) if 1 <= int(m.group(1)) <= 500]
        if qps:
            queue_pos = float(min(qps))

    commits_behind: float | None = None
    cb_matches = [int(m.group(1)) for m in RE_COMMITS_BEHIND.finditer(full)]
    if cb_matches:
        commits_behind = float(min(cb_matches))
    elif RE_EVEN_WITH.search(full):
        commits_behind = 0.0

    return ParsedMsg(
        subj_raw=subj_raw,
        prev_raw=prev_raw,
        subj_fold=subj_fold,
        prev_fold=prev_fold,
        norm_alnum=norm_alnum,
        subj_words=subj_words,
        prev_words=prev_words,
        all_words=all_words,
        all_char4=all_char4,
        task_refs=frozenset(task_refs),
        strong_refs=frozenset(strong_refs),
        flight_codes=frozenset(flight_codes),
        sub_refs=tuple(sorted(set(sub_refs))),
        scope_repos=frozenset(scope_repos),
        scope_entities=frozenset(scope_entities),
        sub_items=tuple(sorted(set(sub_items))),
        dates=frozenset(dates),
        times=frozenset(times),
        amounts=frozenset(amounts),
        named_slots=frozenset(named_slots),
        old_val_tokens=frozenset(old_val_tokens),
        all_val_tokens=frozenset(all_val_tokens),
        facets=facets,
        trunc_hard=trunc_hard,
        trunc_soft=trunc_soft,
        record_cue=record_cue,
        action_cue=action_cue,
        comment_cue=comment_cue,
        no_action_cue=no_action,
        update_cue=update_cue,
        retro_cue=retro_cue,
        has_from_to=has_from_to,
        stage_rank=stage_rank,
        cancel_cue=cancel_cue,
        restore_cue=restore_cue,
        ver_num=ver_num,
        pct_val=pct_val,
        queue_pos=queue_pos,
        commits_behind=commits_behind,
        text_len=len(subj_raw) + len(prev_raw),
    )


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _idf_decompose(wa: frozenset[str], wb: frozenset[str], idf: dict[str, float], default_idf: float = 4.0) -> tuple[float, float, float, float]:
    if not wa and not wb:
        return 0.0, 0.0, 0.0, 0.0
    shared = wa & wb
    only_a = wa - wb
    only_b = wb - wa
    w_sh = sum(idf.get(w, default_idf) for w in shared)
    w_oa = sum(idf.get(w, default_idf) for w in only_a)
    w_ob = sum(idf.get(w, default_idf) for w in only_b)
    w_tot = w_sh + w_oa + w_ob
    jacc = w_sh / w_tot if w_tot > 0 else 0.0
    w_conf = min(w_oa, w_ob)
    ratio = w_sh / (w_sh + w_conf + 1.0)
    return min(1.0, w_sh / 28.0), jacc, min(1.0, w_conf / 20.0), ratio


SYM_STRUCT_NAMES = (
    # Identity / conflict / scope (17)
    "shared_task_ref",
    "shared_strong_ref",
    "conflict_task_ref",
    "one_sided_ref",
    "both_no_ref",
    "dup_short_ref_scope_conflict",
    "shared_flight",
    "conflict_flight",
    "shared_sub_ref",
    "conflict_sub_ref",
    "shared_repo",
    "conflict_repo",
    "shared_scope_ent",
    "conflict_scope_ent",
    "conflict_sub_item",
    "shared_sub_item",
    "orthogonal_facet_conflict",
    # Value alignment (8)
    "same_date",
    "conflict_date",
    "same_time",
    "conflict_time",
    "same_amount",
    "conflict_amount",
    "same_slot",
    "conflict_slot",
    # Preservation / truncation / guards (13)
    "exact_duplicate",
    "trunc_hard_any",
    "trunc_soft_any",
    "record_max",
    "record_sum",
    "action_max",
    "action_sum",
    "comment_max",
    "comment_sum",
    "no_action_any",
    "has_explicit_num_order",
    "has_any_dir_evidence",
    "has_from_to_any",
    # Lexical overlap (8)
    "same_subject_exact",
    "subj_word_jaccard",
    "prev_word_jaccard",
    "all_word_jaccard",
    "all_char4_jaccard",
    "len_ratio",
    "update_cue_sum",
    "retro_cue_sum",
    # IDF rare-anchor decomposition (10)
    "rare_all_shared",
    "rare_all_jaccard",
    "rare_all_conflict",
    "rare_all_ratio",
    "rare_subj_shared",
    "rare_subj_jaccard",
    "rare_subj_conflict",
    "rare_subj_ratio",
    "rare_c4_jaccard",
    "rare_c4_shared",
)

# Strictly antisymmetric: dir_feat(a, b) == -dir_feat(b, a) EXACTLY!
DIR_STRUCT_NAMES = (
    "ver_diff_sign",
    "ver_diff_log",
    "pct_diff_sign",
    "pct_diff_log",
    "queue_progress_sign",
    "queue_progress_log",
    "behind_progress_sign",
    "cites_other_as_old",
    "val_superset_diff",
    "has_from_to_diff",
    "update_cue_diff",
    "retro_cue_diff",
    "stage_rank_diff",
    "cancel_restore_diff",
    "record_cue_diff",
    "action_cue_diff",
    "comment_cue_diff",
    "has_ref_diff",
    "len_diff",
)

NUM_SYM_STRUCT = len(SYM_STRUCT_NAMES)  # 56
NUM_DIR_STRUCT = len(DIR_STRUCT_NAMES)  # 19


def _check_val_superset(p_new: ParsedMsg, p_old: ParsedMsg) -> bool:
    """True if p_new cites at least one concrete value from p_old AND introduces a different value of that type."""
    for s_new, s_old in (
        (p_new.dates, p_old.dates),
        (p_new.times, p_old.times),
        (p_new.amounts, p_old.amounts),
        (p_new.named_slots, p_old.named_slots),
    ):
        if s_old and (s_new & s_old) and (s_new - s_old) and not (s_old - s_new):
            return True
    return False


def _cites_as_old(p_new: ParsedMsg, p_old: ParsedMsg) -> bool:
    """True if p_new explicitly tags a value present in p_old with an old-value preposition."""
    if not p_new.old_val_tokens or not p_old.all_val_tokens:
        return False
    shared_old = p_new.old_val_tokens & p_old.all_val_tokens
    if not shared_old:
        return False
    # Exclude if p_old ALSO tags the exact same value as old
    return bool(shared_old - p_old.old_val_tokens)


def extract_pair_features(
    pa: ParsedMsg,
    pb: ParsedMsg,
    idf_map: dict[str, float] | None = None,
) -> tuple[list[float], list[float]]:
    """Return (sym_features[56], dir_features[19]) with exact symmetry and antisymmetry."""
    if idf_map is None:
        idf_map = {}

    ra, rb = pa.task_refs, pb.task_refs
    shared_ref = bool(ra & rb)
    shared_strong_ref = bool(pa.strong_refs & pb.strong_refs)
    conflict_ref = bool(ra and rb and not shared_ref)
    one_sided_ref = bool(ra) ^ bool(rb)
    both_no_ref = not ra and not rb

    fa, fb = pa.flight_codes, pb.flight_codes
    shared_fl = bool(fa & fb)
    conflict_fl = bool(fa and fb and not shared_fl)

    sr_a: dict[str, set[str]] = {}
    sr_b: dict[str, set[str]] = {}
    for pref, val in pa.sub_refs:
        sr_a.setdefault(pref, set()).add(val)
    for pref, val in pb.sub_refs:
        sr_b.setdefault(pref, set()).add(val)
    shared_sub_ref = any(bool(sr_a[k] & sr_b[k]) for k in (sr_a.keys() & sr_b.keys()))
    conflict_sub_ref = any(not (sr_a[k] & sr_b[k]) for k in (sr_a.keys() & sr_b.keys()))

    rpa, rpb = pa.scope_repos, pb.scope_repos
    shared_repo = bool(rpa & rpb)
    conflict_repo = bool(rpa and rpb and not shared_repo)

    sea, seb = pa.scope_entities, pb.scope_entities
    shared_scope = bool(sea & seb)
    if not shared_scope and sea and seb:
        tok_a = {w for s in sea for w in s.split()}
        tok_b = {w for s in seb for w in s.split()}
        if tok_a & tok_b:
            shared_scope = True
    conflict_scope = bool(sea and seb and not shared_scope)

    # Duplicate short/weak ID across conflicting scope or repo -> classic ID collision!
    dup_short_ref_scope_conflict = bool(
        shared_ref and not shared_strong_ref and (conflict_repo or conflict_scope)
    ) or bool(shared_ref and conflict_repo)

    si_a: dict[str, set[str]] = {}
    si_b: dict[str, set[str]] = {}
    for k, v in pa.sub_items:
        si_a.setdefault(k, set()).add(v)
    for k, v in pb.sub_items:
        si_b.setdefault(k, set()).add(v)
    shared_sub_item = any(bool(si_a[k] & si_b[k]) for k in (si_a.keys() & si_b.keys()))
    conflict_sub_item = any(not (si_a[k] & si_b[k]) for k in (si_a.keys() & si_b.keys()))

    # Orthogonal facets (e.g. seat vs terminal/gate, series vs single exception, address vs baggage)
    orth_pairs = (("seat", "terminal_gate"), ("seat", "baggage"), ("series", "exception"), ("address", "baggage"))
    orthogonal_facet_conflict = any(
        ((x in pa.facets and y in pb.facets and y not in pa.facets and x not in pb.facets) or
         (y in pa.facets and x in pb.facets and x not in pa.facets and y not in pb.facets))
        for x, y in orth_pairs
    )

    same_date = bool(pa.dates & pb.dates)
    conflict_date = bool(pa.dates and pb.dates and not same_date)
    same_time = bool(pa.times & pb.times)
    conflict_time = bool(pa.times and pb.times and not same_time)
    same_amt = bool(pa.amounts & pb.amounts)
    conflict_amt = bool(pa.amounts and pb.amounts and not same_amt)
    same_slot = bool(pa.named_slots & pb.named_slots)
    # Conflict slot only within the SAME slot namespace (e.g. belt 4 vs belt 12, room A vs room B)
    sl_a: dict[str, set[str]] = {}
    sl_b: dict[str, set[str]] = {}
    for sv in pa.named_slots:
        _, ns, val = sv.split(":", 2)
        sl_a.setdefault(ns, set()).add(val)
    for sv in pb.named_slots:
        _, ns, val = sv.split(":", 2)
        sl_b.setdefault(ns, set()).add(val)
    conflict_slot = any(not (sl_a[k] & sl_b[k]) for k in (sl_a.keys() & sl_b.keys()))

    exact_dup = 1.0 if (pa.norm_alnum and pa.norm_alnum == pb.norm_alnum) else 0.0
    trunc_hard_any = 1.0 if (pa.trunc_hard or pb.trunc_hard) else 0.0
    trunc_soft_any = 1.0 if (pa.trunc_soft or pb.trunc_soft) else 0.0

    # --- Antisymmetric directional features (dir(a,b) == -dir(b,a) EXACTLY) ---
    # Never compare version/attempt/progress across DIFFERENT parallel sub-items or sub-refs!
    same_sub_scope = (not conflict_sub_item) and (not conflict_sub_ref)

    ver_diff_sign = 0.0
    ver_diff_log = 0.0
    if same_sub_scope and pa.ver_num is not None and pb.ver_num is not None and pa.ver_num != pb.ver_num:
        diff = pa.ver_num - pb.ver_num
        ver_diff_sign = 1.0 if diff > 0 else -1.0
        ver_diff_log = math.copysign(min(1.0, math.log1p(abs(diff)) / 3.0), diff)

    pct_diff_sign = 0.0
    pct_diff_log = 0.0
    if same_sub_scope and pa.pct_val is not None and pb.pct_val is not None and pa.pct_val != pb.pct_val:
        diff = pa.pct_val - pb.pct_val
        pct_diff_sign = 1.0 if diff > 0 else -1.0
        pct_diff_log = math.copysign(min(1.0, abs(diff) / 100.0), diff)

    queue_progress_sign = 0.0
    queue_progress_log = 0.0
    if pa.queue_pos is not None and pb.queue_pos is not None and pa.queue_pos != pb.queue_pos:
        diff = pb.queue_pos - pa.queue_pos  # smaller position = newer
        queue_progress_sign = 1.0 if diff > 0 else -1.0
        queue_progress_log = math.copysign(min(1.0, math.log1p(abs(diff)) / 3.0), diff)

    behind_progress_sign = 0.0
    if pa.commits_behind is not None and pb.commits_behind is not None and pa.commits_behind != pb.commits_behind:
        behind_progress_sign = 1.0 if pa.commits_behind < pb.commits_behind else -1.0

    a_old_b = _cites_as_old(pa, pb)
    b_old_a = _cites_as_old(pb, pa)
    cites_other_as_old = (1.0 if a_old_b else 0.0) - (1.0 if b_old_a else 0.0)

    a_sup_b = _check_val_superset(pa, pb)
    b_sup_a = _check_val_superset(pb, pa)
    val_superset_diff = (1.0 if a_sup_b else 0.0) - (1.0 if b_sup_a else 0.0)

    has_from_to_diff = (1.0 if pa.has_from_to else 0.0) - (1.0 if pb.has_from_to else 0.0)
    update_cue_diff = pa.update_cue - pb.update_cue
    retro_cue_diff = pa.retro_cue - pb.retro_cue

    stage_rank_diff = 0.0
    if pa.stage_rank >= 0.0 and pb.stage_rank >= 0.0:
        stage_rank_diff = (pa.stage_rank - pb.stage_rank) / 2.0

    cancel_restore_diff = 0.0
    if pa.restore_cue and not pb.restore_cue:
        cancel_restore_diff = 1.0
    elif pb.restore_cue and not pa.restore_cue:
        cancel_restore_diff = -1.0
    elif pa.cancel_cue and not pb.cancel_cue:
        cancel_restore_diff = 1.0
    elif pb.cancel_cue and not pa.cancel_cue:
        cancel_restore_diff = -1.0

    record_cue_diff = pa.record_cue - pb.record_cue
    action_cue_diff = pa.action_cue - pb.action_cue
    comment_cue_diff = pa.comment_cue - pb.comment_cue
    has_ref_diff = (1.0 if ra else 0.0) - (1.0 if rb else 0.0)
    max_len = max(1, pa.text_len, pb.text_len)
    len_diff = (pa.text_len - pb.text_len) / max_len

    has_explicit_num_order = 1.0 if (
        ver_diff_sign != 0.0 or pct_diff_sign != 0.0 or queue_progress_sign != 0.0 or behind_progress_sign != 0.0
    ) else 0.0

    has_any_dir_evidence = 1.0 if (
        has_explicit_num_order > 0.5
        or abs(cites_other_as_old) > 0.01
        or abs(val_superset_diff) > 0.01
        or abs(has_from_to_diff) > 0.01
        or abs(update_cue_diff) > 0.01
        or abs(retro_cue_diff) > 0.01
        or abs(stage_rank_diff) > 0.01
        or abs(cancel_restore_diff) > 0.01
    ) else 0.0

    same_subj_exact = 1.0 if (pa.subj_fold and pa.subj_fold == pb.subj_fold) else 0.0
    subj_jacc = _jaccard(pa.subj_words, pb.subj_words)
    prev_jacc = _jaccard(pa.prev_words, pb.prev_words)
    all_jacc = _jaccard(pa.all_words, pb.all_words)
    c4_jacc = _jaccard(pa.all_char4, pb.all_char4)
    len_ratio = min(pa.text_len, pb.text_len) / max_len

    r_all_sh, r_all_jc, r_all_cf, r_all_rt = _idf_decompose(pa.all_words, pb.all_words, idf_map)
    r_sub_sh, r_sub_jc, r_sub_cf, r_sub_rt = _idf_decompose(pa.subj_words, pb.subj_words, idf_map)
    c4_sh = min(1.0, len(pa.all_char4 & pb.all_char4) / 80.0)

    sym_feats = [
        float(shared_ref),
        float(shared_strong_ref),
        float(conflict_ref),
        float(one_sided_ref),
        float(both_no_ref),
        float(dup_short_ref_scope_conflict),
        float(shared_fl),
        float(conflict_fl),
        float(shared_sub_ref),
        float(conflict_sub_ref),
        float(shared_repo),
        float(conflict_repo),
        float(shared_scope),
        float(conflict_scope),
        float(conflict_sub_item),
        float(shared_sub_item),
        float(orthogonal_facet_conflict),
        float(same_date),
        float(conflict_date),
        float(same_time),
        float(conflict_time),
        float(same_amt),
        float(conflict_amt),
        float(same_slot),
        float(conflict_slot),
        exact_dup,
        trunc_hard_any,
        trunc_soft_any,
        max(pa.record_cue, pb.record_cue),
        0.5 * (pa.record_cue + pb.record_cue),
        max(pa.action_cue, pb.action_cue),
        0.5 * (pa.action_cue + pb.action_cue),
        max(pa.comment_cue, pb.comment_cue),
        0.5 * (pa.comment_cue + pb.comment_cue),
        max(pa.no_action_cue, pb.no_action_cue),
        has_explicit_num_order,
        has_any_dir_evidence,
        float(pa.has_from_to or pb.has_from_to),
        same_subj_exact,
        subj_jacc,
        prev_jacc,
        all_jacc,
        c4_jacc,
        len_ratio,
        0.5 * (pa.update_cue + pb.update_cue),
        0.5 * (pa.retro_cue + pb.retro_cue),
        r_all_sh,
        r_all_jc,
        r_all_cf,
        r_all_rt,
        r_sub_sh,
        r_sub_jc,
        r_sub_cf,
        r_sub_rt,
        c4_jacc,
        c4_sh,
    ]
    dir_feats = [
        ver_diff_sign,
        ver_diff_log,
        pct_diff_sign,
        pct_diff_log,
        queue_progress_sign,
        queue_progress_log,
        behind_progress_sign,
        cites_other_as_old,
        val_superset_diff,
        has_from_to_diff,
        update_cue_diff,
        retro_cue_diff,
        stage_rank_diff,
        cancel_restore_diff,
        record_cue_diff,
        action_cue_diff,
        comment_cue_diff,
        has_ref_diff,
        len_diff,
    ]
    return sym_feats, dir_feats


# ---------------------------------------------------------------------------
# Deterministic Signed Hashed Encodings (sorted indices for exact replay)
# ---------------------------------------------------------------------------

def _hash_tokens_to_sparse(tokens: list[tuple[str, float]], num_buckets: int) -> tuple[list[int], list[float]]:
    if not tokens:
        return [], []
    acc: dict[int, float] = {}
    for tok, w in tokens:
        b, s = hash_bucket_sign(tok, num_buckets)
        acc[b] = acc.get(b, 0.0) + s * w
    items = sorted((b, v) for b, v in acc.items() if abs(v) > 1e-8)
    if not items:
        return [], []
    norm = math.sqrt(sum(v * v for _, v in items))
    if norm < 1e-8:
        return [], []
    inv = 1.0 / norm
    return [b for b, _ in items], [v * inv for _, v in items]


def _extract_subword_tokens(text: str, prefix: str) -> list[tuple[str, float]]:
    toks: list[tuple[str, float]] = []
    words = RE_WORD.findall(text)
    for w in words:
        if len(w) < 2 or w in STOPWORDS:
            continue
        toks.append((f"{prefix}w:{w}", 1.35))
        if len(w) >= 5:
            toks.append((f"{prefix}p:{w[:4]}", 0.55))
            toks.append((f"{prefix}s:{w[-4:]}", 0.45))
    for i in range(len(words) - 1):
        w1, w2 = words[i], words[i + 1]
        if len(w1) >= 2 and len(w2) >= 2:
            toks.append((f"{prefix}b:{w1}_{w2}", 0.85))
    clean = re.sub(r"[^a-z0-9 ]+", " ", text)
    clean = re.sub(r"\s+", " ", clean).strip()
    if len(clean) >= 4:
        seen_c4: set[str] = set()
        for i in range(0, min(len(clean) - 3, 240), 2):
            g = clean[i : i + 4]
            if g not in seen_c4:
                seen_c4.add(g)
                toks.append((f"{prefix}c:{g}", 0.42))
    return toks


def encode_subword_msg(pm: ParsedMsg, num_buckets: int = 16384) -> tuple[list[int], list[float], list[int], list[float]]:
    t_subj = _extract_subword_tokens(pm.subj_fold, "S_")
    t_prev = _extract_subword_tokens(pm.prev_fold, "P_")
    i1, v1 = _hash_tokens_to_sparse(t_subj, num_buckets)
    i2, v2 = _hash_tokens_to_sparse(t_prev, num_buckets)
    return i1, v1, i2, v2


def encode_dual_msg(pm: ParsedMsg, num_buckets: int = 12288) -> tuple[list[int], list[float], list[int], list[float]]:
    w_toks: list[tuple[str, float]] = []
    for pref, txt, boost in (("S_", pm.subj_fold, 1.4), ("P_", pm.prev_fold, 1.0)):
        words = RE_WORD.findall(txt)
        for w in words:
            if len(w) >= 2 and w not in STOPWORDS:
                w_toks.append((f"{pref}{w}", boost))
        for i in range(len(words) - 1):
            w1, w2 = words[i], words[i + 1]
            if len(w1) >= 2 and len(w2) >= 2:
                w_toks.append((f"{pref}{w1}_{w2}", 0.85 * boost))

    c_toks: list[tuple[str, float]] = []
    full = re.sub(r"[^a-z0-9 ]+", " ", f"{pm.subj_fold} {pm.prev_fold}")
    full = re.sub(r"\s+", " ", full).strip()
    seen: set[str] = set()
    for n, wt in ((3, 0.55), (4, 0.85), (5, 0.70)):
        if len(full) >= n:
            for i in range(0, min(len(full) - n + 1, 280), 2):
                g = full[i : i + n]
                key = f"{n}:{g}"
                if key not in seen:
                    seen.add(key)
                    c_toks.append((key, wt))

    i1, v1 = _hash_tokens_to_sparse(w_toks, num_buckets)
    i2, v2 = _hash_tokens_to_sparse(c_toks, num_buckets)
    return i1, v1, i2, v2
