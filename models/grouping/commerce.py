"""Generate the synthetic commerce comparison pairs."""

import random
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta


LANGUAGES = ("en", "de", "fr", "it")
DOMAINS = {"orders": "ORD", "invoices": "INV", "reservations": "RSV"}
CASES_PER_LANGUAGE = 20
SEED = 74109


# Each row contains two subject and preview pairs for one language, in LANGUAGES order.
COPY = {
    "eta": """
Delivery estimate | We expect your {product} to arrive on {day}. ~ Your delivery date | Our current estimate for your {product} is {day}.
Voraussichtliche Zustellung | Wir rechnen damit, dass Ihre Bestellung am {day} bei Ihnen ankommt. ~ Ihr Liefertermin | Aktuell erwarten wir die Lieferung für den {day}.
Date de livraison estimée | Votre commande ({product}) devrait arriver le {day}. ~ Votre livraison | Nous prévoyons de vous livrer le {day}.
Consegna prevista | L'ordine con {product} dovrebbe arrivare il {day}. ~ Data di consegna | Al momento prevediamo la consegna per il {day}.
""",
    "eta_revision": """
Delivery feed update | Dispatch revision {revision} puts delivery on {day}. The revision number comes from the warehouse. ~ Estimated delivery | Warehouse schedule v{revision} gives {day} for delivery.
Liefertermin aus dem Lager | Im Versandplan des Lagers steht in Version {revision} der {day} als Liefertermin. ~ Ihre Zustellung | Stand des Lagerplans: Version {revision}, Zustellung am {day}.
Prévision de livraison | La version {revision} du planning de l'entrepôt prévoit une livraison le {day}. ~ Suivi de votre commande | Planning de l'entrepôt, révision {revision}. Livraison prévue le {day}.
Aggiornamento consegna | Il piano del magazzino, versione {revision}, prevede la consegna per il {day}. ~ Quando arriva l'ordine | Consegna prevista il {day} secondo la revisione {revision} del magazzino.
""",
    "pickup": """
Your collection slot | The shop has you down for collection on {day} at {time}. ~ When to collect | The current pickup time for your order is {day} at {time}.
Ihr Abholtermin | Der Laden hat die Abholung für den {day} um {time} Uhr eingetragen. ~ Abholung im Laden | Ihr aktueller Abholtermin ist am {day} um {time} Uhr.
Votre créneau de retrait | Le magasin a prévu votre retrait le {day} à {time}. ~ Retrait en magasin | Votre créneau de retrait actuel est le {day} à {time}.
Ritiro in negozio | Il negozio ha fissato il ritiro per il {day} alle {time}. ~ Orario di ritiro | Il ritiro è previsto il {day} alle {time}.
""",
    "warehouse_wait": """
Warehouse status | Your order ({product}) is in the packing queue. ~ We're getting your order ready | The warehouse has picked the items for your order ({product}). They are waiting to be packed.
Status im Lager | Ihre Bestellung ({product}) wartet auf das Verpacken. ~ Wir bereiten Ihre Bestellung vor | Die Artikel für Ihre Bestellung ({product}) sind zusammengestellt und warten auf das Verpacken.
Suivi de la préparation | Votre commande ({product}) est en attente d'emballage. ~ Votre commande se prépare | L'entrepôt a rassemblé les articles de votre commande ({product}). Il reste à les emballer.
Stato in magazzino | Il tuo ordine ({product}) è in coda per l'imballaggio. ~ Stiamo preparando il tuo ordine | Il magazzino ha raccolto gli articoli dell'ordine ({product}) e deve ancora imballarli.
""",
    "warehouse_pack": """
Warehouse status | We packed your order ({product}). The box is waiting for the carrier. ~ Your order has been packed | The warehouse has sealed the box for your order ({product}).
Status im Lager | Ihre Bestellung ({product}) ist verpackt. Das Paket wartet auf den Versanddienst. ~ Ihre Bestellung ist verpackt | Das Lager hat das Paket für Ihre Bestellung ({product}) verschlossen.
Suivi de la préparation | Votre commande ({product}) est emballée. Le colis attend le transporteur. ~ Votre commande est emballée | L'entrepôt a fermé le colis de votre commande ({product}).
Stato in magazzino | Abbiamo finito di imballare l'ordine ({product}). Il pacco attende il corriere. ~ Il tuo ordine è imballato | Il magazzino ha chiuso il pacco per l'ordine ({product}).
""",
    "handoff": """
Delivery instructions on file | The driver will leave the parcel at {drop}. ~ Where we'll leave the parcel | The agreed drop-off point is {drop}.
Hinterlegter Ablageort | Der Zustelldienst legt das Paket hier ab: {drop}. ~ Ablageort für Ihr Paket | Für diese Lieferung ist folgender Ort vereinbart: {drop}.
Lieu de dépôt prévu | Le livreur déposera le colis ici : {drop}. ~ Où sera déposé votre colis | Le lieu convenu pour cette livraison est le suivant : {drop}.
Punto di consegna | Il corriere lascerà il pacco qui: {drop}. ~ Dove lasceremo il pacco | Il punto concordato per la consegna è questo: {drop}.
""",
    "carrier": """
Carrier for your order | We have assigned the parcel to {carrier}. It is still at our warehouse. ~ Dispatch arrangements | {carrier} is due to collect this parcel from our warehouse.
Versanddienst für Ihre Bestellung | Für das Paket ist {carrier} vorgesehen. Es liegt noch bei uns im Lager. ~ Übergabe an den Versanddienst | Laut aktuellem Plan holt {carrier} das Paket in unserem Lager ab.
Transport de votre colis | Nous avons confié l'enlèvement à {carrier}. Le colis est encore dans notre entrepôt. ~ Enlèvement à l'entrepôt | Nous attendons {carrier} pour enlever votre colis.
Corriere assegnato | Abbiamo assegnato la spedizione a {carrier}. Il pacco è ancora nel nostro magazzino. ~ Ritiro dal magazzino | Il ritiro del pacco dal nostro magazzino è affidato a {carrier}.
""",
    "parcel": """
Delivery estimate for parcel {part} | We expect parcel {part} of your order on {day}. The other parcel travels separately. ~ Parcel {part} is on its way | Your order ships in two boxes. This notice covers box {part}, due on {day}.
Liefertermin für Paket {part} | Paket {part} Ihrer Bestellung kommt voraussichtlich am {day}. Das andere Paket ist separat unterwegs. ~ Paket {part} ist unterwegs | Ihre Bestellung kommt in zwei Paketen. Hier geht es um Paket {part}, voraussichtlich am {day}.
Livraison du colis {part} | Nous attendons le colis {part} de votre commande le {day}. L'autre colis voyage séparément. ~ Le colis {part} est en route | Votre commande part en deux colis. Ce message concerne le colis {part}, attendu le {day}.
Consegna del collo {part} | Il collo {part} del tuo ordine dovrebbe arrivare il {day}. L'altro viaggia separatamente. ~ Il collo {part} è in viaggio | L'ordine viaggia in due colli. Questo avviso riguarda il collo {part}, previsto per il {day}.
""",
    "receipt": """
Your order receipt | We charged {amount} for your {product}. Your itemized receipt is attached. ~ Receipt for your purchase | You paid {amount}. The receipt for this order is attached.
Beleg für Ihre Bestellung | Wir haben {amount} für {product} abgebucht. Den Einzelbeleg finden Sie im Anhang. ~ Kaufbeleg | Sie haben {amount} bezahlt. Der Beleg zur Bestellung hängt an.
Votre reçu d'achat | Nous avons débité {amount} pour votre commande ({product}). Le reçu détaillé est en pièce jointe. ~ Reçu de paiement | Vous avez payé {amount}. Vous trouverez le reçu de votre commande en pièce jointe.
Ricevuta dell'ordine | Abbiamo addebitato {amount} per l'ordine con {product}. In allegato trovi la ricevuta con il dettaglio. ~ Ricevuta di acquisto | Hai pagato {amount}. La ricevuta dell'ordine è allegata.
""",
    "return_label": """
Your return label is ready | Please attach the enclosed label to the first item and hand it in by {day}. ~ Label for the first item | Print the attached return label for the item you already received. Drop it off by {day}.
Ihr Rücksendeetikett | Kleben Sie das beigefügte Etikett auf das Paket mit dem ersten Artikel und geben Sie es bis zum {day} ab. ~ Ersten Artikel zurücksenden | Drucken Sie das Etikett für den bereits gelieferten Artikel aus. Geben Sie die Rücksendung bis zum {day} ab.
Votre étiquette de retour | Collez l'étiquette jointe sur le colis du premier article et déposez-le avant le {day}. ~ Retour du premier article | Imprimez l'étiquette jointe pour l'article déjà livré. Déposez le colis avant le {day}.
Etichetta di reso | Applica l'etichetta allegata al pacco con il primo articolo e consegnalo entro il {day}. ~ Restituisci il primo articolo | Stampa l'etichetta allegata per l'articolo che hai già ricevuto. Consegna il pacco entro il {day}.
""",
    "address_action": """
Please confirm the building number | We still need the building number to dispatch your order. Reply by {deadline}. ~ We need part of your delivery address | Reply with the building number by {deadline} so the warehouse can release the parcel.
Bitte bestätigen Sie die Hausnummer | Für den Versand fehlt uns noch die Hausnummer. Antworten Sie bitte bis zum {deadline}. ~ In Ihrer Lieferadresse fehlt die Hausnummer | Teilen Sie uns die Hausnummer bis zum {deadline} mit, damit das Lager das Paket freigeben kann.
Confirmez le numéro de rue | Il nous manque le numéro de rue pour expédier votre commande. Merci de répondre avant le {deadline}. ~ Il manque un élément dans votre adresse | Indiquez-nous votre numéro de rue avant le {deadline} pour que l'entrepôt puisse expédier le colis.
Conferma il numero civico | Ci manca il numero civico per spedire l'ordine. Rispondi entro il {deadline}. ~ L'indirizzo di consegna è incompleto | Rispondi con il numero civico entro il {deadline} così il magazzino può spedire il pacco.
""",
    "cancel_order": """
Order canceled | We canceled the purchase at your request. The warehouse will stop dispatch. ~ Cancellation confirmation | Your order has been canceled. There is no parcel on the way.
Bestellung storniert | Wir haben den Kauf auf Ihren Wunsch storniert. Das Lager stoppt den Versand. ~ Bestätigung Ihrer Stornierung | Ihre Bestellung ist storniert. Es ist kein Paket unterwegs.
Commande annulée | Nous avons annulé l'achat à votre demande. L'entrepôt arrête l'expédition. ~ Confirmation d'annulation | Nous avons annulé votre commande. Aucun colis n'est en route.
Ordine annullato | Abbiamo annullato l'acquisto su tua richiesta. Il magazzino fermerà la spedizione. ~ Conferma di annullamento | Abbiamo annullato l'ordine. Non ci sono pacchi in viaggio.
""",
    "store_order": """
Delivery estimate for {branch} | The order placed with the {branch} storefront is due on {day}. The reference is local to that store. ~ Your {branch} order | We estimate delivery on {day}. Each storefront has its own order numbers.
Liefertermin für {branch} | Ihre Bestellung im Shop {branch} kommt voraussichtlich am {day}. Die Nummer gilt nur in diesem Shop. ~ Ihre Bestellung bei {branch} | Wir rechnen mit einer Lieferung am {day}. Jeder Shop hat einen eigenen Nummernkreis.
Livraison de la boutique {branch} | La commande passée dans la boutique {branch} devrait arriver le {day}. Cette référence est propre à la boutique. ~ Votre commande chez {branch} | Nous prévoyons une livraison le {day}. Chaque boutique utilise sa propre numérotation.
Consegna del negozio {branch} | L'ordine del negozio {branch} dovrebbe arrivare il {day}. Il riferimento è valido per quel negozio. ~ Il tuo ordine da {branch} | La consegna è prevista per il {day}. Ogni negozio usa una propria numerazione.
""",
    "draft": """
Invoice preview | The working draft for {project} shows {amount}. This is a preview and nothing is due yet. ~ Draft amount for {project} | The current draft total is {amount}. We'll send the invoice separately.
Rechnungsvorschau | Der Entwurf für {project} weist {amount} aus. Es ist noch keine Zahlung fällig. ~ Entwurfsbetrag für {project} | Der aktuelle Entwurf beläuft sich auf {amount}. Die Rechnung erhalten Sie separat.
Aperçu de facture | Le brouillon pour {project} affiche {amount}. Aucun paiement n'est encore dû. ~ Montant provisoire pour {project} | Le brouillon indique un total de {amount}. La facture sera envoyée séparément.
Anteprima della fattura | La bozza per {project} riporta {amount}. Non c'è ancora nulla da pagare. ~ Importo provvisorio per {project} | La bozza riporta un totale di {amount}. Ti invieremo la fattura a parte.
""",
    "draft_revision": """
Draft invoice total | The billing ledger preview, revision {revision}, shows {amount}. Nothing is due on this preview. ~ Preview for {project} | Ledger version {revision} shows a draft total of {amount}. The invoice will follow separately.
Betrag im Rechnungsentwurf | Die Vorschau aus der Buchhaltung, Version {revision}, weist {amount} aus. Es ist noch keine Zahlung fällig. ~ Rechnungsvorschau für {project} | Version {revision} der Buchhaltung weist im Entwurf {amount} aus. Die Rechnung folgt separat.
Total provisoire | L'aperçu du registre de facturation, version {revision}, affiche {amount}. Aucun paiement n'est dû. ~ Aperçu pour {project} | La version {revision} du registre indique un total provisoire de {amount}. La facture suivra séparément.
Totale in bozza | L'anteprima del registro di fatturazione, versione {revision}, riporta {amount}. Non c'è ancora nulla da pagare. ~ Anteprima per {project} | La versione {revision} del registro indica un totale provvisorio di {amount}. La fattura arriverà a parte.
""",
    "autopay": """
Automatic payment date | We plan to collect {amount} on {day}. No action is needed. ~ Your scheduled debit | We have {amount} scheduled for collection on {day}. The debit runs automatically.
Termin für den Einzug | Wir ziehen {amount} voraussichtlich am {day} ein. Sie müssen nichts tun. ~ Geplanter Lastschrifteinzug | Der Einzug über {amount} ist für den {day} vorgesehen. Er erfolgt automatisch.
Date du prélèvement | Nous prévoyons de prélever {amount} le {day}. Vous n'avez rien à faire. ~ Votre prélèvement prévu | Le prélèvement de {amount} est prévu le {day}. Il aura lieu automatiquement.
Data dell'addebito automatico | Prevediamo di addebitare {amount} il {day}. Non devi fare nulla. ~ Addebito programmato | L'addebito di {amount} è in programma per il {day} e verrà effettuato in automatico.
""",
    "review_queue": """
Invoice review status | Billing has queued your query about the {project} invoice for review. ~ Your billing query | We logged your query for {project}. It is waiting for a reviewer.
Stand der Rechnungsprüfung | Die Buchhaltung hat Ihre Rückfrage zur Rechnung für {project} zur Prüfung vorgemerkt. ~ Ihre Rechnungsanfrage | Ihre Anfrage zur Rechnung für {project} wartet auf die Prüfung.
Suivi de votre demande | Le service de facturation a reçu votre demande sur la facture de {project}. Elle est en attente de traitement. ~ Votre question sur la facture | Votre demande concernant {project} attend d'être examinée.
Stato della verifica | L'ufficio fatturazione ha messo in coda la richiesta sulla fattura di {project}. ~ La tua richiesta sulla fattura | Abbiamo registrato la richiesta per {project}. È in attesa di verifica.
""",
    "review_active": """
Invoice review status | The billing team is reviewing your query about the {project} invoice. ~ Your billing query is under review | Billing has started checking the charges you asked about for {project}.
Stand der Rechnungsprüfung | Die Buchhaltung prüft jetzt Ihre Rückfrage zur Rechnung für {project}. ~ Ihre Rechnungsanfrage wird bearbeitet | Die Buchhaltung prüft die von Ihnen gemeldeten Beträge für {project}.
Suivi de votre demande | Le service de facturation examine votre demande concernant {project}. ~ Votre facture est en cours de vérification | Nous vérifions les montants que vous avez signalés pour {project}.
Stato della verifica | L'ufficio fatturazione sta esaminando la richiesta sulla fattura di {project}. ~ Verifica della fattura in corso | L'ufficio fatturazione sta controllando gli importi che hai segnalato per {project}.
""",
    "billing_desk": """
Team assigned to your billing query | The query is with {desk}. You don't need to reply. ~ Billing review contact | {desk} is handling your review. We'll write again when there is a decision.
Zuständige Stelle für Ihre Rechnungsanfrage | Ihre Anfrage liegt bei {desk}. Sie brauchen nicht zu antworten. ~ Bearbeitung Ihrer Rechnungsanfrage | {desk} bearbeitet Ihre Anfrage. Wir melden uns nach der Entscheidung.
Service chargé de votre demande | Votre demande est entre les mains de {desk}. Aucune réponse n'est attendue. ~ Suivi de la vérification | {desk} examine votre facture. Nous vous écrirons après la décision.
Chi segue la tua richiesta | La richiesta è in carico a {desk}. Non occorre rispondere. ~ Verifica della fattura | La verifica è affidata a {desk}. Ti scriveremo quando sarà conclusa.
""",
    "statement": """
Upcoming statement date | We expect to issue the statement for {project} on {day}. ~ When your statement will be ready | The statement for {project} is due to appear in your account on {day}.
Termin für die Abrechnung | Die Abrechnung für {project} soll am {day} erscheinen. ~ Ihre nächste Abrechnung | Wir rechnen damit, dass die Abrechnung für {project} am {day} im Konto bereitsteht.
Date de votre prochain relevé | Nous prévoyons d'émettre le relevé pour {project} le {day}. ~ Disponibilité du relevé | Le relevé pour {project} devrait apparaître dans votre compte le {day}.
Data del prossimo estratto conto | Prevediamo di pubblicare l'estratto conto per {project} il {day}. ~ Disponibilità dell'estratto conto | L'estratto conto per {project} dovrebbe comparire nel tuo account il {day}.
""",
    "issued_invoice": """
Your invoice for {project} | The issued invoice for {amount} is attached. ~ Invoice ready | Download the attached invoice for {project}. The total is {amount}.
Ihre Rechnung für {project} | Die ausgestellte Rechnung über {amount} finden Sie im Anhang. ~ Rechnung verfügbar | Die Rechnung für {project} hängt an. Der Gesamtbetrag beträgt {amount}.
Votre facture pour {project} | La facture émise de {amount} est en pièce jointe. ~ Votre facture est disponible | Téléchargez la facture pour {project} en pièce jointe. Le total est de {amount}.
La tua fattura per {project} | In allegato trovi la fattura emessa per {amount}. ~ Fattura disponibile | Scarica la fattura allegata per {project}. Il totale è di {amount}.
""",
    "credit_note": """
Credit note issued | The attached credit note for {amount} applies to the invoice shown in this message. ~ Credit against your invoice | We've attached the credit note for {amount}. Keep it with the invoice for {project}.
Gutschrift zur Rechnung | Die Gutschrift über {amount} im Anhang gehört zur Rechnung mit der angegebenen Nummer. ~ Gutschrift verfügbar | Die Gutschrift über {amount} hängt an. Legen Sie sie zur Rechnung für {project}.
Avoir émis | L'avoir joint de {amount} s'applique à la facture indiquée dans ce message. ~ Avoir sur votre facture | L'avoir de {amount} est joint. Conservez-le avec la facture pour {project}.
Nota di credito emessa | La nota di credito allegata di {amount} si riferisce alla fattura indicata nel messaggio. ~ Nota di credito per la tua fattura | Abbiamo allegato la nota di credito di {amount}. Conservala insieme alla fattura per {project}.
""",
    "installment": """
Installment {part} is due | Please pay installment {part}, {amount}, by {day}. Your plan has two separate payments. ~ Reminder for installment {part} | The {amount} payment for installment {part} is due on {day}.
Rate {part} ist fällig | Bitte zahlen Sie Rate {part} über {amount} bis zum {day}. Ihr Ratenplan umfasst zwei getrennte Zahlungen. ~ Erinnerung an Rate {part} | Für Rate {part} sind am {day} {amount} fällig.
Échéance du versement {part} | Merci de régler le versement {part} de {amount} avant le {day}. L'échéancier prévoit deux paiements distincts. ~ Rappel pour le versement {part} | Le versement {part} de {amount} est attendu le {day}.
Scadenza della rata {part} | Versa la rata {part} di {amount} entro il {day}. Il piano prevede due pagamenti separati. ~ Promemoria per la rata {part} | La rata {part} di {amount} scade il {day}.
""",
    "part_receipt": """
Receipt for your first payment | We've attached a receipt for the deposit of {amount}. A balance remains on the invoice. ~ We received your deposit | Your receipt for the {amount} deposit is attached.
Beleg für Ihre erste Zahlung | Der Beleg über die Anzahlung von {amount} hängt an. Auf der Rechnung bleibt ein Restbetrag offen. ~ Ihre Anzahlung ist eingegangen | Den Beleg über die Anzahlung von {amount} finden Sie im Anhang.
Reçu du premier versement | Le reçu de l'acompte de {amount} est joint. Il reste un solde sur la facture. ~ Nous avons reçu votre acompte | Le reçu de votre acompte de {amount} est en pièce jointe.
Ricevuta del primo pagamento | La ricevuta dell'acconto di {amount} è allegata. Resta un saldo da pagare sulla fattura. ~ Abbiamo ricevuto il tuo acconto | In allegato trovi la ricevuta dell'acconto di {amount}.
""",
    "balance": """
Remaining payment due | After your deposit, the outstanding balance is {amount}. Please pay by {day}. ~ Please pay the remaining balance | Your deposit is on file. The final {amount} is due on {day}.
Restbetrag fällig | Nach Ihrer Anzahlung sind noch {amount} offen. Bitte zahlen Sie bis zum {day}. ~ Bitte zahlen Sie den Restbetrag | Ihre Anzahlung ist erfasst. Die restlichen {amount} sind am {day} fällig.
Solde à régler | Après déduction de votre acompte, il reste {amount} à régler avant le {day}. ~ Rappel pour le solde | Nous avons enregistré votre acompte. Le solde de {amount} est dû le {day}.
Saldo da pagare | Dopo l'acconto restano {amount} da pagare entro il {day}. ~ Versa il saldo | Abbiamo registrato l'acconto. Il saldo di {amount} scade il {day}.
""",
    "billing_address": """
Confirm the billing address | Please confirm the address to use on your next invoice by {day}. ~ Address needed for the next billing cycle | Use your account to confirm your billing address before {day}.
Rechnungsadresse bestätigen | Bitte bestätigen Sie bis zum {day} die Adresse für Ihre nächste Rechnung. ~ Adresse für die nächste Abrechnung | Bestätigen Sie Ihre Rechnungsadresse bis zum {day} im Konto.
Confirmez votre adresse de facturation | Merci de confirmer avant le {day} l'adresse à utiliser sur votre prochaine facture. ~ Adresse pour la prochaine facture | Confirmez votre adresse de facturation dans votre compte avant le {day}.
Conferma l'indirizzo di fatturazione | Conferma entro il {day} l'indirizzo da usare sulla prossima fattura. ~ Indirizzo per il prossimo ciclo di fatturazione | Conferma il tuo indirizzo di fatturazione nell'account entro il {day}.
""",
    "corrected_invoice": """
Corrected invoice for {project} | We've attached the corrected invoice for {amount}. Keep the original alongside it in your records. ~ Your revised invoice | The revised PDF for {project} is attached with a total of {amount}. It refers to the original invoice number quoted here.
Korrigierte Rechnung für {project} | Die korrigierte Rechnung über {amount} hängt an. Bewahren Sie auch das Original in Ihren Unterlagen auf. ~ Ihre berichtigte Rechnung | Im Anhang liegt das korrigierte PDF für {project} über {amount}. Es verweist auf die hier genannte ursprüngliche Rechnungsnummer.
Facture rectifiée pour {project} | La facture rectifiée de {amount} est en pièce jointe. Conservez l'original avec ce document. ~ Votre facture corrigée | Le PDF corrigé pour {project} est joint. Le total est de {amount}. Le document reprend le numéro de la facture d'origine indiqué ici.
Fattura rettificata per {project} | La fattura rettificata di {amount} è allegata. Conserva anche la fattura originale. ~ La tua fattura corretta | Il PDF corretto per {project} è allegato. Il totale è di {amount}. Il documento riporta il numero della fattura originale indicato qui.
""",
    "project_invoice": """
Invoice preview for {project} | The draft shows {amount}. This reference belongs to the separate ledger for {project}. ~ Billing draft in {project} | We have a working total of {amount}. Each project ledger numbers its own invoices.
Rechnungsvorschau für {project} | Der Entwurf weist {amount} aus. Die Nummer gehört zur separaten Buchhaltung für {project}. ~ Abrechnungsentwurf für {project} | Der vorläufige Gesamtbetrag ist {amount}. Jedes Projekt hat einen eigenen Nummernkreis.
Aperçu de facture pour {project} | Le brouillon indique {amount}. Cette référence est propre au registre du projet {project}. ~ Projet de facture pour {project} | Le total provisoire est de {amount}. Chaque projet utilise sa propre numérotation.
Anteprima della fattura per {project} | La bozza riporta {amount}. Il riferimento appartiene al registro separato di {project}. ~ Bozza di fatturazione per {project} | Il totale provvisorio è di {amount}. Ogni registro di progetto numera le proprie fatture.
""",
    "arrival": """
Your reservation time | We have you booked at {venue} on {day} at {time}. ~ When to arrive at {venue} | Your current arrival time is {time} on {day}.
Ihre Reservierungszeit | Bei {venue} ist für Sie am {day} um {time} Uhr reserviert. ~ Ihre Ankunft bei {venue} | Ihre aktuelle Ankunftszeit ist am {day} um {time} Uhr.
Horaire de votre réservation | Votre réservation chez {venue} est prévue le {day} à {time}. ~ Votre arrivée chez {venue} | L'heure d'arrivée prévue est {time} le {day}.
Orario della prenotazione | La tua prenotazione presso {venue} è fissata per il {day} alle {time}. ~ A che ora arrivare | L'orario previsto da {venue} è il {day} alle {time}.
""",
    "slot_revision": """
Arrival time from {venue} | The venue's booking sheet, revision {revision}, gives {day} at {time} for your arrival. ~ Reservation calendar update | Booking calendar v{revision} has your reservation on {day} at {time}.
Ankunftszeit bei {venue} | Im Reservierungsplan des Hauses steht in Version {revision} der {day} um {time} Uhr. ~ Stand im Reservierungskalender | Der Kalender führt Ihre Reservierung in Version {revision} am {day} um {time} Uhr.
Heure d'arrivée chez {venue} | La version {revision} du planning de l'établissement indique une arrivée le {day} à {time}. ~ Mise à jour du planning | Le planning des réservations, version {revision}, indique le {day} à {time}.
Orario di arrivo presso {venue} | La versione {revision} del registro della struttura indica il {day} alle {time}. ~ Aggiornamento del calendario | Il calendario, versione {revision}, riporta la prenotazione il {day} alle {time}.
""",
    "table": """
Where your table is booked | The host has assigned your table at {venue} to {area}. ~ Table location at {venue} | Your table is currently in this section: {area}.
Bereich für Ihren Tisch | {venue} hat Ihren Tisch in diesem Bereich eingeplant: {area}. ~ Ihr Tisch bei {venue} | Ihr Tisch ist aktuell für diesen Bereich vorgesehen: {area}.
Emplacement de votre table | {venue} vous a attribué une table dans cet espace : {area}. ~ Votre table chez {venue} | Votre table se trouve dans la zone suivante : {area}.
Posizione del tuo tavolo | {venue} ha assegnato il tuo tavolo a questa zona: {area}. ~ Il tuo tavolo da {venue} | La zona prevista per il tuo tavolo è questa: {area}.
""",
    "waiting_list": """
Your waitlist position | {venue} has you at number {position}. We'll contact you if a place opens up. ~ Waitlist update | You're currently in position {position} for {day} at {venue}.
Ihr Platz auf der Warteliste | Bei {venue} stehen Sie auf Platz {position}. Wir melden uns, sobald ein Platz frei wird. ~ Stand der Warteliste | Für den {day} stehen Sie bei {venue} aktuell auf Platz {position}.
Votre place sur la liste d'attente | Vous êtes en position {position} chez {venue}. Nous vous contacterons si une place se libère. ~ Suivi de la liste d'attente | Vous êtes en position {position} pour le {day} chez {venue}.
Posizione in lista d'attesa | Sei al numero {position} per {venue}. Ti contatteremo se si libera un posto. ~ Aggiornamento della lista d'attesa | Per il {day} sei in posizione {position} presso {venue}.
""",
    "checkout": """
Checkout time for your stay | {venue} has recorded checkout on {day} by {time}. ~ When to check out | The checkout time for your stay at {venue} is {time} on {day}.
Abreisezeit für Ihren Aufenthalt | Bei {venue} ist die Abreise für den {day} bis {time} Uhr eingetragen. ~ Ihre Abreise | Für Ihren Aufenthalt bei {venue} ist die Abreise am {day} bis {time} Uhr vorgesehen.
Heure de départ | {venue} a enregistré un départ le {day} avant {time}. ~ Votre départ de l'établissement | Pour votre séjour chez {venue}, le départ est prévu le {day} avant {time}.
Orario di partenza | {venue} ha registrato la partenza per il {day} entro le {time}. ~ Il tuo check-out | Per il soggiorno presso {venue} il check-out è previsto il {day} entro le {time}.
""",
    "seat": """
Seat assigned to your booking | Your current seat at {venue} is {seat}. Any admission ticket you already have remains valid. ~ Your seat at {venue} | The room plan currently has you in seat {seat}. Use your admission ticket as usual.
Sitzplatz für Ihre Reservierung | Ihr aktueller Sitzplatz bei {venue} ist {seat}. Ein bereits ausgestelltes Ticket bleibt gültig. ~ Ihr Sitzplatz bei {venue} | Im Sitzplan ist Platz {seat} für Sie vorgesehen. Benutzen Sie Ihr Ticket wie gewohnt.
Place attribuée à votre réservation | Votre place chez {venue} est la {seat}. Votre billet reste valable si vous en avez déjà un. ~ Votre place chez {venue} | Le plan de salle vous attribue la place {seat}. Utilisez votre billet comme d'habitude.
Posto assegnato alla prenotazione | Il tuo posto attuale presso {venue} è il {seat}. Se hai già un biglietto, resta valido. ~ Il tuo posto da {venue} | La pianta della sala ti assegna il posto {seat}. Usa il biglietto come previsto.
""",
    "ticket": """
Your admission ticket | The attached ticket is your entry pass for {venue}. Show it at the door. ~ Ticket for your visit | Bring the attached ticket to {venue} on {day}. Staff will scan it at entry.
Ihre Eintrittskarte | Zeigen Sie die Eintrittskarte im Anhang am Eingang bei {venue} vor. ~ Ticket für Ihren Besuch | Bringen Sie das Ticket im Anhang am {day} zu {venue} mit. Es wird am Eingang gescannt.
Votre billet d'entrée | Présentez le billet joint à l'entrée de {venue}. ~ Billet pour votre visite | Apportez le billet joint chez {venue} le {day}. Il sera scanné à l'entrée.
Il tuo biglietto d'ingresso | Mostra il biglietto allegato all'ingresso di {venue}. ~ Biglietto per la visita | Porta il biglietto allegato presso {venue} il {day}. Il personale lo scansionerà all'ingresso.
""",
    "group_slot": """
Group booking, party {part} | Party {part} is due at {venue} on {day} at {time}. The other party keeps its own slot. ~ Arrival for party {part} | This is the arrival time for party {part} in your group booking: {day} at {time}.
Gruppenreservierung, Teilgruppe {part} | Teilgruppe {part} wird bei {venue} am {day} um {time} Uhr erwartet. Die andere Teilgruppe hat einen eigenen Termin. ~ Ankunft der Teilgruppe {part} | Für Teilgruppe {part} ist die Ankunft am {day} um {time} Uhr vorgesehen.
Réservation de groupe, sous-groupe {part} | Le sous-groupe {part} est attendu chez {venue} le {day} à {time}. L'autre sous-groupe conserve son créneau. ~ Arrivée du sous-groupe {part} | Le sous-groupe {part} de votre réservation est attendu le {day} à {time}.
Prenotazione di gruppo, sottogruppo {part} | Il sottogruppo {part} è atteso presso {venue} il {day} alle {time}. L'altro sottogruppo mantiene il proprio orario. ~ Arrivo del sottogruppo {part} | Per il sottogruppo {part} l'arrivo è previsto il {day} alle {time}.
""",
    "deposit": """
Pay the booking deposit | {venue} is holding your slot. Please pay the deposit of {amount} by {deadline} to keep it. ~ Deposit still due | Please pay {amount} by {deadline} to hold your reservation at {venue}.
Anzahlung für Ihre Reservierung | {venue} hält den Termin für Sie frei. Bitte zahlen Sie die Anzahlung von {amount} bis zum {deadline}. ~ Anzahlung noch offen | Zahlen Sie bitte bis zum {deadline} {amount}, damit Ihre Reservierung bei {venue} bestehen bleibt.
Acompte pour votre réservation | {venue} vous garde le créneau. Merci de verser {amount} avant le {deadline} pour le conserver. ~ Acompte à régler | Versez {amount} avant le {deadline} pour conserver votre réservation chez {venue}.
Versa l'acconto per la prenotazione | {venue} tiene l'orario per te. Per mantenerlo versa {amount} entro il {deadline}. ~ Acconto ancora da pagare | Versa {amount} entro il {deadline} per mantenere la prenotazione presso {venue}.
""",
    "deposit_receipt": """
Receipt for your booking deposit | We collected {amount} for your reservation at {venue}. The receipt is attached. ~ Deposit received | Your receipt for the {amount} deposit is attached.
Beleg für Ihre Anzahlung | Wir haben {amount} für Ihre Reservierung bei {venue} erhalten. Der Beleg hängt an. ~ Anzahlung eingegangen | Den Beleg über Ihre Anzahlung von {amount} finden Sie im Anhang.
Reçu de votre acompte | Nous avons reçu {amount} pour votre réservation chez {venue}. Le reçu est en pièce jointe. ~ Acompte reçu | Le reçu de votre acompte de {amount} est joint.
Ricevuta dell'acconto | Abbiamo ricevuto {amount} per la prenotazione presso {venue}. La ricevuta è allegata. ~ Acconto ricevuto | La ricevuta dell'acconto di {amount} è allegata.
""",
    "cancel_reservation": """
Reservation canceled | {venue} has released your reservation for {day}. ~ Cancellation confirmation | We have canceled your booking at {venue}. You no longer have a slot on {day}.
Reservierung storniert | {venue} hat Ihren Termin am {day} freigegeben. ~ Bestätigung Ihrer Stornierung | Wir haben Ihre Buchung bei {venue} storniert. Ihr Termin am {day} entfällt.
Réservation annulée | {venue} a libéré votre créneau du {day}. ~ Confirmation d'annulation | Nous avons annulé votre réservation chez {venue}. Votre créneau du {day} est libéré.
Prenotazione annullata | {venue} ha liberato l'orario che avevi il {day}. ~ Conferma di annullamento | Abbiamo annullato la prenotazione presso {venue}. L'orario del {day} non è più riservato.
""",
    "venue_booking": """
Your arrival at {branch} | The {branch} location has you booked on {day} at {time}. The booking number is local to that location. ~ Reservation at {branch} | Your arrival is set for {day} at {time}. This location uses its own booking numbers.
Ihre Ankunft bei {branch} | Der Standort {branch} erwartet Sie am {day} um {time} Uhr. Die Buchungsnummer gilt für diesen Standort. ~ Reservierung bei {branch} | Ihre Ankunft ist am {day} um {time} Uhr vorgesehen. Der Standort vergibt eigene Buchungsnummern.
Votre arrivée chez {branch} | Le site {branch} vous attend le {day} à {time}. Le numéro de réservation est propre à ce site. ~ Réservation au site {branch} | Votre arrivée est prévue le {day} à {time}. Ce site utilise sa propre numérotation.
Arrivo presso {branch} | La sede {branch} ti aspetta il {day} alle {time}. Il numero di prenotazione vale solo per questa sede. ~ Prenotazione presso {branch} | L'arrivo è previsto il {day} alle {time}. Questa sede usa una propria numerazione.
""",
}


@dataclass(frozen=True)
class Side:
    copy: str
    ref: str = "main"
    values: str = ""


@dataclass(frozen=True)
class Family:
    name: str
    first: Side
    second: Side
    relation: str = "replace"
    source_revision: bool = False


FAMILIES = {
    "orders": (
        Family("delivery_estimate", Side("eta"), Side("eta", values="day")),
        Family("collection_slot", Side("pickup"), Side("pickup", values="day time")),
        Family("packing_progress", Side("warehouse_wait"), Side("warehouse_pack")),
        Family("delivery_handoff", Side("handoff"), Side("handoff", values="drop")),
        Family("carrier_reassignment", Side("carrier"), Side("carrier", values="carrier")),
        Family("warehouse_feed_revision", Side("eta_revision"), Side("eta_revision", values="day revision"), source_revision=True),
        Family("split_parcels", Side("parcel"), Side("parcel", values="part day"), "keep_both"),
        Family("receipt_and_estimate", Side("receipt"), Side("eta", values="day"), "keep_both"),
        Family("return_label_and_inbound_parcel", Side("return_label"), Side("parcel", values="part day"), "keep_both"),
        Family("address_request_and_estimate", Side("address_action"), Side("eta", values="day"), "keep_both"),
        Family("order_cancellation_and_receipt", Side("receipt"), Side("cancel_order"), "keep_both"),
        Family("ambiguous_delivery_estimate", Side("eta"), Side("eta", "missing", "day"), "keep_both"),
        Family("distinct_orders_same_item", Side("eta"), Side("eta", "other"), "unrelated"),
        Family("local_store_numbers", Side("store_order"), Side("store_order", values="branch"), "unrelated"),
    ),
    "invoices": (
        Family("draft_total", Side("draft"), Side("draft", values="amount")),
        Family("automatic_debit_date", Side("autopay"), Side("autopay", values="day")),
        Family("invoice_review_progress", Side("review_queue"), Side("review_active")),
        Family("billing_team_assignment", Side("billing_desk"), Side("billing_desk", values="desk")),
        Family("statement_publication_date", Side("statement"), Side("statement", values="day")),
        Family("billing_ledger_revision", Side("draft_revision"), Side("draft_revision", values="amount revision"), source_revision=True),
        Family("invoice_and_credit_note", Side("issued_invoice"), Side("credit_note", values="amount"), "keep_both"),
        Family("separate_installments", Side("installment"), Side("installment", values="part amount day"), "keep_both"),
        Family("deposit_receipt_and_balance", Side("part_receipt"), Side("balance", values="amount day"), "keep_both"),
        Family("invoice_and_next_address_request", Side("issued_invoice"), Side("billing_address", values="day"), "keep_both"),
        Family("original_and_rectified_invoice", Side("issued_invoice"), Side("corrected_invoice", values="amount"), "keep_both"),
        Family("ambiguous_automatic_debit", Side("autopay"), Side("autopay", "missing", "day"), "keep_both"),
        Family("distinct_invoices_same_amount", Side("autopay"), Side("autopay", "other"), "unrelated"),
        Family("local_ledger_numbers", Side("project_invoice"), Side("project_invoice", values="project"), "unrelated"),
    ),
    "reservations": (
        Family("arrival_time", Side("arrival"), Side("arrival", values="time")),
        Family("table_section", Side("table"), Side("table", values="area")),
        Family("waitlist_position", Side("waiting_list"), Side("waiting_list", values="position")),
        Family("checkout_time", Side("checkout"), Side("checkout", values="time")),
        Family("seat_assignment", Side("seat"), Side("seat", values="seat")),
        Family("booking_sheet_revision", Side("slot_revision"), Side("slot_revision", values="time revision"), source_revision=True),
        Family("booking_time_and_ticket", Side("arrival"), Side("ticket"), "keep_both"),
        Family("separate_group_arrivals", Side("group_slot"), Side("group_slot", values="part time"), "keep_both"),
        Family("booking_time_and_deposit_due", Side("deposit"), Side("arrival", values="time"), "keep_both"),
        Family("seat_assignment_and_ticket", Side("ticket"), Side("seat", values="seat"), "keep_both"),
        Family("cancellation_and_deposit_receipt", Side("deposit_receipt"), Side("cancel_reservation"), "keep_both"),
        Family("ambiguous_arrival_time", Side("arrival"), Side("arrival", "missing", "time"), "keep_both"),
        Family("distinct_bookings_same_slot", Side("arrival"), Side("arrival", "other"), "unrelated"),
        Family("local_venue_numbers", Side("venue_booking"), Side("venue_booking", values="branch"), "unrelated"),
    ),
}


PRODUCTS = (
    ("desk lamp", "die Schreibtischlampe", "lampe de bureau", "lampada da scrivania"),
    ("set of tea cups", "das Teetassenset", "service à thé", "servizio da tè"),
    ("bike pump", "die Fahrradpumpe", "pompe à vélo", "pompa per bici"),
    ("bench cushion", "das Bankpolster", "coussin de banc", "cuscino da panca"),
    ("coffee grinder", "die Kaffeemühle", "moulin à café", "macinacaffè"),
    ("two linen pillowcases", "die beiden Leinenbezüge", "deux taies en lin", "due federe di lino"),
    ("garden hose", "der Gartenschlauch", "tuyau d'arrosage", "tubo da giardino"),
    ("ceramic plant pot", "der Keramiktopf", "pot de fleurs en céramique", "vaso in ceramica"),
    ("storage crate", "die Aufbewahrungskiste", "caisse de rangement", "cassetta portaoggetti"),
)
DROPS = (
    ("the parcel room", "Paketraum", "local à colis", "locale pacchi"),
    ("the service desk", "Empfang", "accueil", "portineria"),
    ("the locker by the loading bay", "Paketfach an der Laderampe", "casier près du quai", "armadietto presso la baia di carico"),
    ("the side entrance shelf", "Regal am Seiteneingang", "étagère de l'entrée latérale", "scaffale all'ingresso laterale"),
)
AREAS = (
    ("the courtyard", "Innenhof", "la cour", "il cortile"),
    ("the front room", "vorderer Gastraum", "la salle de devant", "la sala davanti"),
    ("the mezzanine", "Galerie", "la mezzanine", "il soppalco"),
    ("the covered terrace", "überdachte Terrasse", "la terrasse couverte", "la terrazza coperta"),
)
DESKS = (
    ("Billing Desk 2", "Team Abrechnung 2", "l'équipe Facturation 2", "Fatturazione 2"),
    ("the adjustments team", "Team Rechnungskorrektur", "l'équipe des régularisations", "Ufficio rettifiche"),
    ("the regional billing team", "regionales Abrechnungsteam", "l'équipe de facturation régionale", "Fatturazione regionale"),
)
CARRIERS = ("Larch Parcel", "Orbel Dispatch", "Tinwick Express", "Velset Courier")
PROJECTS = ("Tern Glassworks", "Nivett Workshop", "Sorrel Field", "Orbel Lighting", "Junet Hall", "Lowchime Studio")
BRANCHES = ("North Arcade", "Junet Lane", "Cedar Steps", "Alder Court", "Larch Yard", "Quince Gate")
VENUES = {
    "table": ("Orbel Table", "Junet Courtyard", "The Quince Room", "Pineglass Kitchen"),
    "waiting_list": ("Lowchime Workshop", "Tinwick Supper Club", "Junet Courtyard", "Nivett Studio"),
    "checkout": ("Larch Yard Rooms", "Quince Gate Lodge", "Nivett House", "Junet Lane Inn"),
    "seat": ("Alder Screen Room", "Orbel Playhouse", "Tinwick Cinema", "Cedar Steps Hall"),
    "ticket": ("Alder Screen Room", "Orbel Playhouse", "Tinwick Cinema", "Cedar Steps Hall"),
}
DEFAULT_VENUES = ("Tinwick Workshop", "Cedar Steps Hall", "Quince Gate Studio", "Nivett House")
MONTHS = (
    "January February March April May June July August September October November December".split(),
    "Januar Februar März April Mai Juni Juli August September Oktober November Dezember".split(),
    "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split(),
    "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre".split(),
)
REF_LABEL = {
    "orders": ("Order", "Bestellung", "Commande", "Ordine"),
    "invoices": ("Invoice ref.", "Rechnungsnr.", "Réf. facture", "Rif. fattura"),
    "reservations": ("Booking ref.", "Buchungsnr.", "Réf. réservation", "Rif. prenotazione"),
}


def parse_copy():
    parsed = {}
    for key, block in COPY.items():
        rows = block.strip().splitlines()
        if len(rows) != len(LANGUAGES):
            raise ValueError(f"Missing translation for {key}")
        parsed[key] = tuple(
            tuple(tuple(part.split(" | ")) for part in row.split(" ~ "))
            for row in rows
        )
        if any(
            len(variants) != 2 or any(len(parts) != 2 or not all(parts) for parts in variants)
            for variants in parsed[key]
        ):
            raise ValueError(f"Invalid copy for {key}")
    return parsed


def local_day(value, lang):
    month = MONTHS[lang][value.month - 1]
    if lang == 0:
        return f"{month} {value.day}"
    if lang == 1:
        return f"{value.day}. {month}"
    if lang == 2 and value.day == 1:
        return f"1er {month}"
    return f"{value.day} {month}"


def local_time(minutes, lang):
    hour, minute = divmod(minutes, 60)
    if lang == 0:
        suffix = "am" if hour < 12 else "pm"
        return f"{hour % 12 or 12}:{minute:02d} {suffix}"
    if lang == 2:
        return f"{hour} h {minute:02d}"
    return f"{hour:02d}:{minute:02d}"


def local_amount(cents, lang):
    units, decimals = divmod(cents, 100)
    if lang == 0:
        return f"€{units}.{decimals:02d}"
    return f"{units},{decimals:02d} €"


def scenario_values(rng, family, lang):
    day = date(2027, 2, 1) + timedelta(days=rng.randrange(300))
    checkout = family.first.copy == "checkout"
    hour = rng.randrange(8, 11) if checkout else rng.randrange(10, 19)
    minute = hour * 60 + rng.choice((0, 10, 15, 20, 30, 45))
    time_change = rng.choice((-45, -30, 30, 45, 60, 90))
    cents = rng.randrange(1850, 48200, 50)
    other_cents = cents + rng.choice((-850, -500, 450, 750, 1250, 2350))
    if family.second.copy == "credit_note":
        other_cents = rng.randrange(350, cents, 50)
    if family.first.copy == "part_receipt":
        other_cents = cents * rng.choice((1, 2, 3))
    revision = rng.randrange(3, 13)
    position = rng.randrange(5, 24)
    seat_row = rng.choice("BCDFGJK")
    seat_num = rng.randrange(3, 26)
    copies = (family.first.copy, family.second.copy)
    venues = next((VENUES[key] for key in copies if key in VENUES), DEFAULT_VENUES)
    projects = rng.sample(PROJECTS, 2)
    branches = rng.sample(BRANCHES, 2)
    values = {
        "product": rng.choice(PRODUCTS)[lang],
        "project": projects[0],
        "branch": branches[0],
        "venue": rng.choice(venues),
        "day": local_day(day, lang),
        "deadline": local_day(day - timedelta(days=rng.randrange(4, 10)), lang),
        "time": local_time(minute, lang),
        "amount": local_amount(cents, lang),
        "position": position,
        "revision": revision,
        "seat": f"{seat_row}{seat_num}",
        "part": 1,
    }
    day_change = (14, 21, 28, 30, 35, 42, 45) if family.first.copy == "installment" else (-3, -2, -1, 1, 2, 3, 5)
    other = {
        "project": projects[1],
        "branch": branches[1],
        "day": local_day(day + timedelta(days=rng.choice(day_change)), lang),
        "time": local_time(minute + time_change, lang),
        "amount": local_amount(other_cents, lang),
        "position": position - rng.randrange(1, 5),
        "revision": revision + rng.choice((1, 1, 2, 3)),
        "seat": f"{seat_row}{seat_num + rng.choice((-2, -1, 1, 2))}",
        "part": 2,
    }
    for field, bank in (("drop", DROPS), ("area", AREAS), ("desk", DESKS)):
        original, replacement = rng.sample(bank, 2)
        values[field], other[field] = original[lang], replacement[lang]
    values["carrier"], other["carrier"] = rng.sample(CARRIERS, 2)
    return values, other


def references(rng, domain, case):
    prefix = DOMAINS[domain]
    letters = "".join(rng.choices("ACDEFGHJKMNPRSTVWXY", k=2))
    number = rng.randrange(12000, 98000)
    last = str(number)
    if case % 4 == 0:
        other_last = last[:-2] + last[-1] + last[-2]
        if other_last == last:
            other_last = str(number + 1)
    elif case % 4 == 1:
        other_last = str(number + 10)
    elif case % 4 == 2:
        other_last = str(number - 1)
    else:
        other_last = str(rng.randrange(99000, 99999)) if case % 8 == 3 else str(number + 100)
    return {"main": (prefix, letters, last), "other": (prefix, letters, other_last), "missing": None}


def display_reference(parts, style):
    prefix, letters, number = parts
    return (
        f"{prefix}-{letters}-{number}",
        f"{prefix.lower()}/{letters.lower()}/{number}",
        f"{prefix}{letters}{number}",
        f"{prefix} {letters} {number}",
        f"{prefix}-{letters} {number}",
        f"{prefix.lower()}.{letters.lower()}.{number}",
        f"{prefix}-{letters}-{number[:2]} {number[2:]}",
    )[style]


def render_message(templates, rng, domain, lang, side, references_by_side, values, alternatives, copy_style):
    subject, preview = templates[side.copy][lang][copy_style]
    fields = values | {field: alternatives[field] for field in side.values.split()}
    subject = subject.format_map(fields)
    preview = preview.format_map(fields)
    reference = references_by_side[side.ref]
    if reference is None:
        return {"subject": subject, "preview": preview}

    ref = display_reference(reference, rng.randrange(7))
    label = REF_LABEL[domain][lang]
    layouts = (
        (f"{subject} [{ref}]", preview),
        (f"{ref} / {subject}", preview),
        (subject, f"{label} {ref} · {preview}"),
        (subject, f"{preview} ({label} {ref})"),
        (f"{subject} ({ref})", f"{label} {ref} · {preview}"),
        (subject, f"{label} #{ref} | {preview}"),
    )
    subject, preview = rng.choice(layouts)
    return {"subject": subject, "preview": preview}


def delivery_times(rng, reverse_arrival, stale_sent_later):
    first_sent = rng.randrange(0, 55)
    second_sent = first_sent + rng.choice((3, 8, 17, 28, 64, 120, 365, 1440))
    if stale_sent_later:
        first_sent, second_sent = second_sent, first_sent

    early_message_sent = second_sent if reverse_arrival else first_sent
    late_message_sent = first_sent if reverse_arrival else second_sent
    early_receipt = early_message_sent + rng.randrange(0, 12)
    late_receipt = max(early_receipt + 1, late_message_sent) + rng.choice((0, 1, 4, 12, 44, 215))
    first_received, second_received = (late_receipt, early_receipt) if reverse_arrival else (early_receipt, late_receipt)
    return (first_sent, first_received), (second_sent, second_received)


def make_rows():
    rng = random.Random(SEED)
    templates = parse_copy()
    rows = []
    for domain, families in FAMILIES.items():
        for family in families:
            for lang, lang_code in enumerate(LANGUAGES):
                ordering = [False, True] * (CASES_PER_LANGUAGE // 2)
                rng.shuffle(ordering)
                copy_pairs = [(0, 0), (0, 1), (1, 0), (1, 1)] * (CASES_PER_LANGUAGE // 4)
                rng.shuffle(copy_pairs)
                for case, (reverse, copy_pair) in enumerate(zip(ordering, copy_pairs, strict=True)):
                    refs = references(rng, domain, case)
                    values, alternatives = scenario_values(rng, family, lang)
                    stale_sent_later = family.source_revision and case % 3 != 0
                    times = delivery_times(rng, reverse, stale_sent_later)
                    messages = [
                        render_message(templates, rng, domain, lang, side, refs, values, alternatives, copy_style)
                        | {"sent": sent, "received": received}
                        for side, copy_style, (sent, received) in zip(
                            (family.first, family.second), copy_pair, times, strict=True
                        )
                    ]
                    label = family.relation
                    if label == "replace":
                        label = "a_replaces_b" if reverse else "b_replaces_a"
                    a, b = reversed(messages) if reverse else messages
                    rows.append({"family": family.name, "domain": domain, "lang": lang_code, "a": a, "b": b, "label": label})

    rng.shuffle(rows)
    return [{"id": f"commerce-{index:05d}"} | row for index, row in enumerate(rows, 1)]


def validate(rows):
    expected = {
        (domain, family.name, lang): CASES_PER_LANGUAGE
        for domain, families in FAMILIES.items()
        for family in families
        for lang in LANGUAGES
    }
    cell_counts = Counter((row["domain"], row["family"], row["lang"]) for row in rows)
    if cell_counts != expected:
        raise ValueError("Unexpected domain, family or language coverage")

    ids = set()
    pairs = set()
    labels = Counter()
    labels_by_family = {}
    reverse_in_each_cell = Counter()
    revision_overrides = Counter()
    for row in rows:
        if set(row) != {"id", "family", "domain", "lang", "a", "b", "label"}:
            raise ValueError(f"Unexpected comparison keys in {row['id']}")
        if not re.fullmatch(r"commerce-\d{5}", row["id"]) or row["id"] in ids:
            raise ValueError(f"Invalid or duplicate ID {row['id']}")
        ids.add(row["id"])

        a, b = row["a"], row["b"]
        for message in (a, b):
            if set(message) != {"subject", "preview", "sent", "received"}:
                raise ValueError(f"Unexpected message keys in {row['id']}")
            if any(not isinstance(message[key], str) or not message[key].strip() for key in ("subject", "preview")):
                raise ValueError(f"Invalid message text in {row['id']}")
            if any(type(message[key]) is not int for key in ("sent", "received")):
                raise ValueError(f"Invalid timestamp in {row['id']}")
            if not 0 <= message["sent"] <= message["received"]:
                raise ValueError(f"Message arrives before send time in {row['id']}")
        if not a["received"] < b["received"] or a["sent"] == b["sent"]:
            raise ValueError(f"Invalid comparison chronology in {row['id']}")

        pair = tuple(sorted((message["subject"], message["preview"]) for message in (a, b)))
        if pair in pairs:
            raise ValueError(f"Duplicate text pair in {row['id']}")
        pairs.add(pair)
        label = row["label"]
        labels[label] += 1
        cell = (row["domain"], row["family"], row["lang"])
        labels_by_family.setdefault(cell, Counter())[label] += 1
        if a["sent"] > b["sent"]:
            reverse_in_each_cell[cell] += 1
        if label in {"a_replaces_b", "b_replaces_a"}:
            winner, loser = (a, b) if label == "a_replaces_b" else (b, a)
            if winner["sent"] < loser["sent"]:
                revision_overrides[cell] += 1

    for domain, families in FAMILIES.items():
        for family in families:
            for lang in LANGUAGES:
                cell = (domain, family.name, lang)
                half = CASES_PER_LANGUAGE // 2
                expected_labels = (
                    {"a_replaces_b": half, "b_replaces_a": half}
                    if family.relation == "replace"
                    else {family.relation: CASES_PER_LANGUAGE}
                )
                if labels_by_family[cell] != expected_labels:
                    raise ValueError(f"Invalid labels for {cell}")
                if not 0 < reverse_in_each_cell[cell] < CASES_PER_LANGUAGE:
                    raise ValueError(f"Missing send or delivery ordering for {cell}")
                if bool(revision_overrides[cell]) != family.source_revision:
                    raise ValueError(f"Invalid source revision chronology for {cell}")
    return labels, sum(reverse_in_each_cell.values()), sum(revision_overrides.values())
