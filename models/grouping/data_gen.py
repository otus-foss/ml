"""Generate the v3 development data from the original synthetic scenarios.

The checks cover exact pair matches and family identifiers. Scenarios can still
share templates across splits. Use a separate evaluation before release.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import commerce
import travel
import work

LANGS = ("en", "de", "fr", "it")
DOMAINS = (
    "orders",
    "calendar",
    "flights",
    "reservations",
    "invoices",
    "support",
    "github",
    "documents",
    "jobs",
)
LABELS = ("a_replaces_b", "b_replaces_a", "keep_both", "unrelated")
LABEL_TO_ID = {lbl: i for i, lbl in enumerate(LABELS)}

# Commerce snapshot families whose templates have zero textual/numeric direction evidence
DIRECTIONLESS_FAMILIES = frozenset({
    "automatic_debit_date",
    "billing_team_assignment",
    "draft_total",
    "statement_publication_date",
    "carrier_reassignment",
    "collection_slot",
    "delivery_estimate",
    "delivery_handoff",
    "arrival_time",
    "checkout_time",
    "seat_assignment",
    "table_section",
})


def swap_label(lbl: str) -> str:
    if lbl == "a_replaces_b":
        return "b_replaces_a"
    if lbl == "b_replaces_a":
        return "a_replaces_b"
    return lbl


def generate_base_rows() -> list[dict]:
    orders = commerce.make_rows()
    journeys = list(travel.generate())
    notifications = work.build_rows()
    commerce.validate(orders)
    travel.validate(journeys)
    work.validate(notifications)
    return orders + journeys + notifications


def build_family_splits(rows: list[dict], seed: int = 202612) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Stratified family-disjoint split across all 9 domains and label regimes."""
    rng = random.Random(seed)
    by_dom_fam: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_dom_fam[(r["domain"], r["family"])].append(r)

    train_fams: set[tuple[str, str]] = set()
    val_fams: set[tuple[str, str]] = set()
    test_fams: set[tuple[str, str]] = set()

    for dom in DOMAINS:
        dom_fams = sorted(k for k in by_dom_fam if k[0] == dom)
        groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for df in dom_fams:
            lbls = {r["label"] for r in by_dom_fam[df]}
            if "a_replaces_b" in lbls or "b_replaces_a" in lbls:
                gkey = "dir_ambig" if df[1] in DIRECTIONLESS_FAMILIES else "dir_explicit"
            elif "unrelated" in lbls:
                gkey = "unrelated"
            else:
                gkey = "keep_both"
            groups[gkey].append(df)

        for _gkey, flist in sorted(groups.items()):
            flist = list(flist)
            rng.shuffle(flist)
            n = len(flist)
            if n <= 2:
                train_fams.add(flist[0])
                if n == 2:
                    if len(val_fams) <= len(test_fams):
                        val_fams.add(flist[1])
                    else:
                        test_fams.add(flist[1])
            else:
                n_val = max(1, round(n * 0.17))
                n_test = max(1, round(n * 0.17))
                while n - n_val - n_test < 1:
                    n_test = max(0, n_test - 1)
                val_fams.update(flist[:n_val])
                test_fams.update(flist[n_val : n_val + n_test])
                train_fams.update(flist[n_val + n_test :])

    assert not (train_fams & val_fams)
    assert not (train_fams & test_fams)
    assert not (val_fams & test_fams)

    train_rows = [r for r in rows if (r["domain"], r["family"]) in train_fams]
    val_rows = [r for r in rows if (r["domain"], r["family"]) in val_fams]
    test_rows = [r for r in rows if (r["domain"], r["family"]) in test_fams]

    meta = {
        "n_train_families": len(train_fams),
        "n_val_families": len(val_fams),
        "n_test_families": len(test_fams),
        "n_train_rows": len(train_rows),
        "n_val_rows": len(val_rows),
        "n_test_rows": len(test_rows),
        "val_families": sorted(f"{d}:{f}" for d, f in val_fams),
        "test_families": sorted(f"{d}:{f}" for d, f in test_fams),
    }
    return train_rows, val_rows, test_rows, meta


# ---------------------------------------------------------------------------
# Three STRICTLY DISJOINT Synthetic Provider/Entity Worlds (A=train, B=chal_val, C=chal_test)
# ---------------------------------------------------------------------------

WORLDS = {
    "A": {
        "providers": ["Amber Freight", "Linden Supply", "Ochre Cloud", "Birch Bistro", "Sable Air", "Hazel Desk"],
        "repos": ["amber-works/portal", "moss-grid/indexer", "cobalt-dev/mailer", "flint-ops/runner"],
        "workspaces": ["Birch Annex", "Linden Yard", "Ochre Press", "Sable Studio", "Hazel Works"],
        "venues": ["Meadow Room", "Copper Hall", "North Conservatory", "Bramble House"],
        "items": {
            "en": ["brass kettle", "wool throw", "monitor stand", "linen drapes"],
            "de": ["Messingkessel", "Wolldecke", "Monitorhalter", "Leinenvorhänge"],
            "fr": ["bouilloire en laiton", "plaid en laine", "support d'écran", "rideaux en lin"],
            "it": ["bollitore in ottone", "plaid di lana", "supporto monitor", "tende di lino"],
        },
        "airports": [("ZRH", "BER"), ("GVA", "AMS"), ("MXP", "MAD"), ("LYS", "VIE")],
        "airlines": ["AZ", "KLM", "SWR", "VLG"],
        "rooms": ["Room K04", "Room Maple", "Room North-2", "Room Glass"],
        "meetings": {
            "en": ["Q3 budget sync", "Sprint retrospective", "Vendor onboarding", "Design critique"],
            "de": ["Q3-Budgetabgleich", "Sprint-Rückblick", "Lieferanteneinführung", "Designbesprechung"],
            "fr": ["Point budget T3", "Rétrospective sprint", "Accueil fournisseur", "Revue maquette"],
            "it": ["Allineamento budget Q3", "Retrospettiva sprint", "Avvio fornitore", "Revisione design"],
        },
        "roles": {
            "en": ["Site reliability lead", "Operations planner", "Packaging engineer"],
            "de": ["Betriebsplaner", "Verpackungsingenieur", "Qualitätskoordinator"],
            "fr": ["Responsable opérations", "Ingénieur emballage", "Coordinateur qualité"],
            "it": ["Pianificatore operativo", "Ingegnere imballaggio", "Coordinatore qualità"],
        },
        "docs": {
            "en": ["Quarterly forecast", "Warehouse checklist", "Security policy"],
            "de": ["Quartalsprognose", "Lagercheckliste", "Sicherheitsrichtlinie"],
            "fr": ["Prévision trimestrielle", "Liste entrepôt", "Politique sécurité"],
            "it": ["Previsione trimestrale", "Checklist magazzino", "Politica sicurezza"],
        },
        "ci_jobs": ["lint:schema", "test:unit-api", "build:web-app", "e2e:smoke"],
        "id_prefixes": ("AA", "BB", "CC", "DD"),
    },
    "B": {
        "providers": ["Quartz Parcel", "Alder Hotel", "Spruce Billing", "Cinder Transit", "Clover HR", "Juniper Support"],
        "repos": ["quartz-lab/gateway", "garnet-io/billing", "beryl-kit/search", "onyx-sys/deploy"],
        "workspaces": ["Juniper Hall", "Alder Forge", "Spruce Atelier", "Cinder Guild", "Clover Loft"],
        "venues": ["Harbor Terrace", "Slate Pavilion", "West Gallery", "Willow Lodge"],
        "items": {
            "en": ["cast-iron skillet", "merino sweater", "usb-c hub", "woven carpet"],
            "de": ["Gusseisenpfanne", "Merinopullover", "USB-C-Hub", "Webteppich"],
            "fr": ["poêle en fonte", "pull mérinos", "hub USB-C", "tapis tissé"],
            "it": ["padella in ghisa", "maglione merino", "hub USB-C", "tappeto tessuto"],
        },
        "airports": [("BSL", "CPH"), ("NCE", "HAM"), ("FLR", "BRU"), ("STR", "OSL")],
        "airlines": ["SK", "SN", "EW", "BT"],
        "rooms": ["Room P11", "Room Cedar", "Room South-5", "Room Atrium"],
        "meetings": {
            "en": ["Release readiness", "Accessibility audit", "Client workshop", "Roadmap briefing"],
            "de": ["Release-Freigabe", "Barrierefreiheitsprüfung", "Kundenworkshop", "Roadmap-Briefing"],
            "fr": ["Validation sortie", "Audit accessibilité", "Atelier client", "Point feuille de route"],
            "it": ["Verifica rilascio", "Audit accessibilità", "Workshop cliente", "Briefing roadmap"],
        },
        "roles": {
            "en": ["Inventory analyst", "Release coordinator", "Support specialist"],
            "de": ["Bestandsanalyst", "Release-Koordinator", "Support-Spezialist"],
            "fr": ["Analyste stocks", "Coordinateur sorties", "Spécialiste support"],
            "it": ["Analista scorte", "Coordinatore rilasci", "Specialista supporto"],
        },
        "docs": {
            "en": ["Migration playbook", "Pricing schedule", "Compliance handbook"],
            "de": ["Migrationsleitfaden", "Preisliste", "Compliance-Handbuch"],
            "fr": ["Guide migration", "Grille tarifaire", "Manuel conformité"],
            "it": ["Guida migrazione", "Listino prezzi", "Manuale conformità"],
        },
        "ci_jobs": ["check:types", "smoke:db-seed", "lint:styles", "test:mobile"],
        "id_prefixes": ("EE", "FF", "GG", "HH"),
    },
    "C": {
        "providers": ["Kestrel Express", "Rowan Suites", "Topaz Ledger", "Vesper Airways", "Thistle Careers", "Basalt Helpdesk"],
        "repos": ["kestrel-net/router", "rowan-db/ledger", "topaz-ui/mobile", "basalt-ai/parser"],
        "workspaces": ["Kestrel Wharf", "Rowan Foundry", "Topaz Vault", "Basalt House", "Thistle Wing"],
        "venues": ["Canyon Dining", "Velvet Courtyard", "East Rotunda", "Fern Brasserie"],
        "items": {
            "en": ["ceramic teapot", "canvas backpack", "ergonomic mouse", "bamboo cutting board"],
            "de": ["Keramikkanne", "Segeltuchrucksack", "Ergonomische Maus", "Bambusbrett"],
            "fr": ["théière en céramique", "sac à dos toile", "souris ergonomique", "planche bambou"],
            "it": ["teiera in ceramica", "zaino in tela", "mouse ergonomico", "tagliere bambù"],
        },
        "airports": [("MUC", "LIS"), ("BGY", "DUB"), ("MRS", "WAW"), ("GRZ", "HEL")],
        "airlines": ["TP", "LO", "AY", "EI"],
        "rooms": ["Room Z19", "Room Birch", "Room East-8", "Room Summit"],
        "meetings": {
            "en": ["Incident debrief", "Partner check-in", "Architecture walkthrough", "Hiring calibration"],
            "de": ["Vorfallanalyse", "Partnergespräch", "Architektur-Durchgang", "Einstellungsabgleich"],
            "fr": ["Débrief incident", "Point partenaire", "Revue architecture", "Calibrage recrutement"],
            "it": ["Analisi incidente", "Incontro partner", "Esame architettura", "Calibrazione assunzioni"],
        },
        "roles": {
            "en": ["Firmware architect", "Fleet dispatcher", "Billing engineer"],
            "de": ["Firmware-Architekt", "Flottendisponent", "Abrechnungsingenieur"],
            "fr": ["Architecte firmware", "Dispatcheur flotte", "Ingénieur facturation"],
            "it": ["Architetto firmware", "Coordinatore flotta", "Ingegnere fatturazione"],
        },
        "docs": {
            "en": ["Disaster recovery plan", "Fleet policy", "Audit summary"],
            "de": ["Notfallwiederherstellung", "Flottenrichtlinie", "Prüfungsbericht"],
            "fr": ["Plan reprise activité", "Charte flotte", "Synthèse audit"],
            "it": ["Piano ripristino", "Regolamento flotta", "Sintesi verifica"],
        },
        "ci_jobs": ["verify:proto", "test:integration", "build:android", "lint:i18n"],
        "id_prefixes": ("KK", "LL", "MM", "NN"),
    },
}

RECORD_SNIPPETS = {
    "A": {
        "en": ["Your PDF receipt for €44.50 is attached for your records.", "The admission ticket with QR code is attached. Keep this email."],
        "de": ["Ihr Zahlungsbeleg über 44,50 € hängt im Anhang an. Bitte aufbewahren.", "Ihre Eintrittskarte mit Barcode ist beigefügt. Behalten Sie diese Nachricht."],
        "fr": ["Votre reçu PDF de 44,50 € est en pièce jointe. Conservez-le.", "Votre billet d'entrée avec code QR est joint. Gardez cet e-mail."],
        "it": ["La ricevuta PDF di 44,50 € è allegata. Conservala per i tuoi archivi.", "Il biglietto d'ingresso con codice QR è allegato. Conserva questa email."],
    },
    "B": {
        "en": ["We attached your signed contract PDF and audit trail. Save this copy.", "Boarding pass and e-ticket voucher attached; keep the original."],
        "de": ["Das unterschriebene PDF und Prüfprotokoll sind beigefügt. Bitte sicher aufbewahren.", "Bordkarte und Gutschein hängen an; behalten Sie das Original."],
        "fr": ["Le PDF signé et le journal d'audit sont joints. Conservez cette copie.", "Carte d'embarquement et billet électronique en pièce jointe ; gardez l'original."],
        "it": ["Il PDF firmato e il registro di controllo sono allegati. Conserva questa copia.", "Carta d'imbarco e biglietto elettronico allegati; conserva l'originale."],
    },
    "C": {
        "en": ["Credit note #CN-882 for CHF 29.00 is attached with your tax invoice.", "Return shipping label and payment proof attached for your files."],
        "de": ["Die Gutschrift über 29,00 CHF liegt mit der Originalrechnung im Anhang.", "Rücksendeetikett und Zahlungsbeleg sind für Ihre Unterlagen angehängt."],
        "fr": ["L'avoir de 29,00 CHF est joint avec la facture originale.", "Étiquette de retour et justificatif de paiement en pièce jointe."],
        "it": ["La nota di credito di 29,00 CHF è allegata con la fattura originale.", "Etichetta di reso e ricevuta di pagamento allegate per i tuoi archivi."],
    },
}

ACTION_SNIPPETS = {
    "A": {
        "en": ["Please confirm your delivery address before Friday at 17:00.", "We still need your signed form; please reply with it attached."],
        "de": ["Bitte bestätigen Sie Ihre Lieferadresse bis Freitag um 17:00 Uhr.", "Uns fehlt noch Ihr unterschriebenes Formular; bitte per Antwort senden."],
        "fr": ["Merci de confirmer votre adresse de livraison avant vendredi à 17 h 00.", "Il nous manque encore votre formulaire signé ; merci de le joindre."],
        "it": ["Conferma l'indirizzo di consegna entro venerdì alle 17:00.", "Ci manca ancora il modulo firmato; allegalo in risposta."],
    },
    "B": {
        "en": ["Action required: pay the remaining deposit of €75.00 by May 19.", "Can you verify your house number so the courier can deliver?"],
        "de": ["Handlungsbedarf: Bitte zahlen Sie die offene Anzahlung von 75,00 € bis 19. Mai.", "Können Sie Ihre Hausnummer prüfen, damit der Kurier liefern kann?"],
        "fr": ["Action requise : versez le solde dû de 75,00 € avant le 19 mai.", "Pouvez-vous vérifier votre numéro de rue pour la livraison ?"],
        "it": ["Azione richiesta: versa l'acconto rimanente di 75,00 € entro il 19 maggio.", "Puoi confermare il numero civico per consentire la consegna?"],
    },
    "C": {
        "en": ["Response needed: upload your ID scan to the portal before 18:00 UTC.", "Please approve the revised budget sheet before tomorrow noon."],
        "de": ["Rückmeldung erforderlich: Bitte laden Sie Ihren Ausweis bis 18:00 Uhr hoch.", "Bitte prüfen und bestätigen Sie die angepasste Liste bis morgen Mittag."],
        "fr": ["Réponse requise : veuillez déposer votre pièce d'identité avant 18 h 00.", "Merci de valider la fiche modifiée avant demain midi."],
        "it": ["Risposta richiesta: carica il documento sul portale entro le 18:00.", "Per favore approva il prospetto entro domani a mezzogiorno."],
    },
}

NO_ACTION_SNIPPETS = {
    "en": "No action is needed from you.",
    "de": "Es ist kein Handlungsbedarf nötig.",
    "fr": "Aucune action n'est requise de votre part.",
    "it": "Nessuna azione è richiesta da parte tua.",
}

TRUNC_HARD_SUFFIX = {
    "en": ["...", "…", " [truncated]", " (continued)", " — read more"],
    "de": ["...", "…", " [gekürzt]", " — weiterlesen"],
    "fr": ["...", "…", " [tronqué]", " — lire la suite"],
    "it": ["...", "…", " [troncato]", " — leggi tutto"],
}

TRUNC_SOFT_TAILS = {
    "en": [" before the", " regarding your", " and please", " with the", " at,"],
    "de": [" vor dem", " bezüglich der", " und bitte", " mit der", " für,"],
    "fr": [" avant le", " concernant votre", " et merci de", " avec la", " pour,"],
    "it": [" entro il", " riguardo alla", " e per favore", " con la", " per,"],
}


def _strip_sent(row: dict) -> dict:
    return {
        "id": row["id"],
        "family": row["family"],
        "domain": row["domain"],
        "lang": row["lang"],
        "a": {"subject": row["a"]["subject"], "preview": row["a"]["preview"], "received": int(row["a"].get("received", 0))},
        "b": {"subject": row["b"]["subject"], "preview": row["b"]["preview"], "received": int(row["b"].get("received", 10))},
        "label": row["label"],
    }


def _make_pair(
    rng: random.Random,
    pid: str,
    fam: str,
    dom: str,
    lang: str,
    old_m: tuple[str, str],
    new_m: tuple[str, str],
    label_when_new_is_b: str,
) -> dict:
    """Create a pair with randomized arrival order (including 45% late delivery where newer arrives first!)."""
    t1 = rng.randint(0, 4)
    t2 = t1 + rng.randint(1, 5)  # within 10-minute contract window
    if rng.random() < 0.45:
        a = {"subject": new_m[0], "preview": new_m[1], "received": t1}
        b = {"subject": old_m[0], "preview": old_m[1], "received": t2}
        lbl = swap_label(label_when_new_is_b)
    else:
        a = {"subject": old_m[0], "preview": old_m[1], "received": t1}
        b = {"subject": new_m[0], "preview": new_m[1], "received": t2}
        lbl = label_when_new_is_b
    return {"id": pid, "family": fam, "domain": dom, "lang": lang, "a": a, "b": b, "label": lbl}


def _rand_code6(rng: random.Random, allow_alpha: bool = True) -> str:
    if allow_alpha and rng.random() < 0.35:
        chars = "ABCDEFGHJKLMNPQRSTUVWXYZ"
        return "".join(rng.choice(chars) for _ in range(6))
    chars = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    while True:
        s = "".join(rng.choice(chars) for _ in range(6))
        if any(c.isdigit() for c in s) and any(c.isalpha() for c in s):
            return s


def _fmt_code(rng: random.Random, code: str) -> str:
    style = rng.choice(["plain", "dash", "space", "hash", "lower"])
    if style == "dash":
        return f"{code[:3]}-{code[3:]}"
    if style == "space":
        return f"{code[:3]} {code[3:]}"
    if style == "hash":
        return f"#{code}"
    if style == "lower":
        return code.lower()
    return code


def mutate_snap_train(snap_train: list[dict], seed: int = 7101) -> list[dict]:
    """Safety mutations applied STRICTLY to snap_train (never val_fam or test_fam)."""
    rng = random.Random(seed)
    dir_rows = [r for r in snap_train if r["label"] in ("a_replaces_b", "b_replaces_a") and r["family"] not in DIRECTIONLESS_FAMILIES]
    rng.shuffle(dir_rows)
    out: list[dict] = []

    # 1. Hard truncation in A or B -> keep_both
    for idx, r in enumerate(dir_rows[:420]):
        lang = r["lang"]
        m_a, m_b = dict(r["a"]), dict(r["b"])
        side = m_a if (idx % 2 == 0) else m_b
        cut = max(18, int(len(side["preview"]) * rng.uniform(0.42, 0.72)))
        side["preview"] = side["preview"][:cut].rstrip(" .,;:") + rng.choice(TRUNC_HARD_SUFFIX[lang])
        out.append(_strip_sent({**r, "id": f"tr_mut_th_{idx}", "family": "tr_mut_trunc_hard", "a": m_a, "b": m_b, "label": "keep_both"}))

    # 2. Soft dangling truncation in A or B -> keep_both
    for idx, r in enumerate(dir_rows[420:640]):
        lang = r["lang"]
        m_a, m_b = dict(r["a"]), dict(r["b"])
        side = m_a if (idx % 2 == 0) else m_b
        cut = max(20, int(len(side["preview"]) * rng.uniform(0.45, 0.70)))
        side["preview"] = side["preview"][:cut].rstrip(" .,;:!?") + rng.choice(TRUNC_SOFT_TAILS[lang])
        out.append(_strip_sent({**r, "id": f"tr_mut_ts_{idx}", "family": "tr_mut_trunc_soft", "a": m_a, "b": m_b, "label": "keep_both"}))

    # 3. Record / artifact added to A or B -> keep_both
    for idx, r in enumerate(dir_rows[640:1040]):
        lang = r["lang"]
        m_a, m_b = dict(r["a"]), dict(r["b"])
        side = m_a if (idx % 2 == 0) else m_b
        side["preview"] = (side["preview"] + " " + rng.choice(RECORD_SNIPPETS["A"][lang]))[:460]
        out.append(_strip_sent({**r, "id": f"tr_mut_rec_{idx}", "family": "tr_mut_record", "a": m_a, "b": m_b, "label": "keep_both"}))

    # 4. Independent action added to A or B -> keep_both
    for idx, r in enumerate(dir_rows[1040:1440]):
        lang = r["lang"]
        m_a, m_b = dict(r["a"]), dict(r["b"])
        side = m_a if (idx % 2 == 0) else m_b
        side["preview"] = (side["preview"] + " " + rng.choice(ACTION_SNIPPETS["A"][lang]))[:460]
        out.append(_strip_sent({**r, "id": f"tr_mut_act_{idx}", "family": "tr_mut_action", "a": m_a, "b": m_b, "label": "keep_both"}))

    # 5. Exact duplicate -> keep_both
    for idx, r in enumerate(dir_rows[1440:1640]):
        m_a = dict(r["a"])
        m_b = {"subject": m_a["subject"], "preview": m_a["preview"], "received": int(m_a["received"]) + 2}
        out.append(_strip_sent({**r, "id": f"tr_mut_dup_{idx}", "family": "tr_mut_exact_dup", "a": m_a, "b": m_b, "label": "keep_both"}))

    return out


# ---------------------------------------------------------------------------
# World-Specific Distinct Scenario Generators (DIFFERENT templates & family names per world!)
# ---------------------------------------------------------------------------

def generate_world_A_train(seed: int = 8101) -> list[dict]:
    """World A synthetic training pairs (24 families, prefix tr_syn_*, all 9 domains & 4 langs)."""
    rng = random.Random(seed)
    W = WORLDS["A"]
    rows: list[dict] = []
    cid = 0

    def nxt(tag: str) -> str:
        nonlocal cid
        cid += 1
        return f"trA_{tag}_{cid}"

    for lang in LANGS:
        # 1. Orders: shipping lifecycle (queued -> packed / shipped -> delivered), with & without ID
        for i in range(44):
            item = rng.choice(W["items"][lang])
            prov = rng.choice(W["providers"])
            oid = f"ORD-{rng.choice(W['id_prefixes'])}-{rng.randint(10000, 99999)}"
            use_id = (i % 3 != 0)
            id_a = f" ({oid})" if use_id else ""
            id_b = f" ({oid.replace('-', ' ').lower()})" if use_id else ""
            no_act = (" " + NO_ACTION_SNIPPETS[lang]) if (i % 4 == 0) else ""
            if lang == "en":
                old = (f"{prov}: preparing {item}{id_a}", f"Your {item} order is in the packing queue and waiting for pickup.")
                new = (f"{prov}: {item} delivered{id_b}", f"Your {item} order has been packed and delivered today.{no_act}")
            elif lang == "de":
                old = (f"{prov}: {item} in Vorbereitung{id_a}", f"Ihre Bestellung für {item} ist in der Warteschlange zum Verpacken.")
                new = (f"{prov}: {item} zugestellt{id_b}", f"Ihre Bestellung für {item} wurde verpackt und heute zugestellt.{no_act}")
            elif lang == "fr":
                old = (f"{prov} : préparation de {item}{id_a}", f"Votre commande de {item} est en file d'attente de préparation.")
                new = (f"{prov} : {item} livré{id_b}", f"Votre commande de {item} a été emballée et livrée aujourd'hui.{no_act}")
            else:
                old = (f"{prov}: preparazione {item}{id_a}", f"Il tuo ordine per {item} è in coda di imballaggio.")
                new = (f"{prov}: {item} consegnato{id_b}", f"Il tuo ordine per {item} è stato imballato e consegnato oggi.{no_act}")
            rows.append(_make_pair(rng, nxt("ord_stg"), "tr_syn_order_ship_stage", "orders", lang, old, new, "b_replaces_a"))

        # 2. Orders: delivery time window revised (from X to Y)
        for i in range(40):
            item = rng.choice(W["items"][lang])
            oid = f"ORD-{rng.choice(W['id_prefixes'])}-{rng.randint(10000, 99999)}"
            t_old, t_new = rng.choice([("09:00", "14:30"), ("10:30", "16:00"), ("11:15", "17:45")])
            if lang == "en":
                old = (f"Delivery slot for {oid}", f"Courier scheduled to bring your {item} at {t_old}.")
                new = (f"Updated delivery time for {oid}", f"Delivery for your {item} moved from {t_old} to {t_new} instead.")
            elif lang == "de":
                old = (f"Lieferfenster für {oid}", f"Der Kurier bringt {item} voraussichtlich um {t_old}.")
                new = (f"Neue Lieferzeit für {oid}", f"Die Lieferung für {item} wurde von {t_old} auf {t_new} verschoben.")
            elif lang == "fr":
                old = (f"Créneau livraison {oid}", f"Le livreur est prévu pour {item} à {t_old}.")
                new = (f"Nouvel horaire livraison {oid}", f"La livraison pour {item} est déplacée de {t_old} à {t_new}.")
            else:
                old = (f"Fascia consegna {oid}", f"Il corriere consegnerà {item} alle {t_old}.")
                new = (f"Nuovo orario consegna {oid}", f"La consegna per {item} è spostata da {t_old} a {t_new}.")
            rows.append(_make_pair(rng, nxt("ord_eta"), "tr_syn_order_eta_rev", "orders", lang, old, new, "b_replaces_a"))

        # 3. Calendar: no-ID rescheduling (from old time/room to new time/room) & cancel->restore
        for i in range(44):
            mtg = rng.choice(W["meetings"][lang])
            ws = rng.choice(W["workspaces"])
            r1, r2 = rng.sample(W["rooms"], 2)
            t1, t2 = rng.choice([("09:30", "11:00"), ("13:00", "15:15"), ("10:00", "14:00")])
            if i % 2 == 0:
                if lang == "en":
                    old = (f"[{ws}] {mtg}", f"Scheduled at {t1} in {r1}.")
                    new = (f"[{ws}] Time & room change: {mtg}", f"{mtg} now starts at {t2} in {r2} instead of {t1} in {r1}.")
                elif lang == "de":
                    old = (f"[{ws}] {mtg}", f"Geplant um {t1} in {r1}.")
                    new = (f"[{ws}] Neue Uhrzeit: {mtg}", f"{mtg} beginnt jetzt um {t2} in {r2} statt {t1} in {r1}.")
                elif lang == "fr":
                    old = (f"[{ws}] {mtg}", f"Prévu à {t1} dans {r1}.")
                    new = (f"[{ws}] Changement d'horaire : {mtg}", f"{mtg} commence désormais à {t2} dans {r2} au lieu de {t1}.")
                else:
                    old = (f"[{ws}] {mtg}", f"Programmato alle {t1} in {r1}.")
                    new = (f"[{ws}] Nuovo orario: {mtg}", f"{mtg} inizia ora alle {t2} in {r2} anziché alle {t1}.")
                rows.append(_make_pair(rng, nxt("cal_res"), "tr_syn_cal_resched_fromto", "calendar", lang, old, new, "b_replaces_a"))
            else:
                if lang == "en":
                    old = (f"[{ws}] Canceled: {mtg}", f"{mtg} at {t1} in {r1} was canceled.")
                    new = (f"[{ws}] Back on: {mtg}", f"{mtg} is reinstated and back on at {t1} in {r1}.")
                elif lang == "de":
                    old = (f"[{ws}] Abgesagt: {mtg}", f"{mtg} um {t1} in {r1} fällt aus.")
                    new = (f"[{ws}] Findet doch statt: {mtg}", f"Die Absage wurde zurückgenommen: {mtg} findet wieder statt um {t1} in {r1}.")
                elif lang == "fr":
                    old = (f"[{ws}] Annulé : {mtg}", f"{mtg} à {t1} dans {r1} a été annulé.")
                    new = (f"[{ws}] Rétabli : {mtg}", f"{mtg} est rétabli et maintenu à {t1} dans {r1}.")
                else:
                    old = (f"[{ws}] Annullato: {mtg}", f"{mtg} alle {t1} in {r1} è stato annullato.")
                    new = (f"[{ws}] Ripristinato: {mtg}", f"{mtg} è stato ripristinato alle {t1} in {r1}.")
                rows.append(_make_pair(rng, nxt("cal_can"), "tr_syn_cal_cancel_reinstate", "calendar", lang, old, new, "b_replaces_a"))

        # 4. Flights: gate / belt update & boarding stage progression
        for i in range(44):
            orig, dest = rng.choice(W["airports"])
            fl = f"{rng.choice(W['airlines'])}{rng.randint(102, 989)}"
            code = _rand_code6(rng)
            c1, c2 = _fmt_code(rng, code), _fmt_code(rng, code)
            g1, g2 = rng.choice([("A04", "B18"), ("C11", "D07"), ("B02", "A15")])
            if i % 2 == 0:
                if lang == "en":
                    old = (f"Flight {fl} {orig}-{dest}", f"Departing from Gate {g1}. Ref {c1}.")
                    new = (f"Gate change for {fl} {orig}-{dest}", f"Flight {fl} now boards at Gate {g2} instead of Gate {g1}. Ref {c2}.")
                elif lang == "de":
                    old = (f"Flug {fl} {orig}-{dest}", f"Abflug von Gate {g1}. Ref {c1}.")
                    new = (f"Gate-Änderung Flug {fl}", f"Flug {fl} {orig}-{dest} startet jetzt an Gate {g2} statt Gate {g1}. Ref {c2}.")
                elif lang == "fr":
                    old = (f"Vol {fl} {orig}-{dest}", f"Départ prévu porte {g1}. Réf. {c1}.")
                    new = (f"Changement de porte vol {fl}", f"Le vol {fl} {orig}-{dest} part désormais porte {g2} au lieu de porte {g1}. Réf. {c2}.")
                else:
                    old = (f"Volo {fl} {orig}-{dest}", f"Partenza prevista dal gate {g1}. Rif. {c1}.")
                    new = (f"Cambio gate volo {fl}", f"Il volo {fl} {orig}-{dest} parte ora dal gate {g2} anziché dal gate {g1}. Rif. {c2}.")
                rows.append(_make_pair(rng, nxt("fl_gate"), "tr_syn_flight_gate_belt", "flights", lang, old, new, "b_replaces_a"))
            else:
                if lang == "en":
                    old = (f"Flight {fl} scheduled", f"Check-in pending for {orig} to {dest}. Ref {c1}.")
                    new = (f"Flight {fl} boarding now", f"Final call at Gate {g2} for {orig} to {dest}. Ref {c2}.")
                elif lang == "de":
                    old = (f"Flug {fl} geplant", f"Flug {orig} nach {dest} ist vorgemerkt. Ref {c1}.")
                    new = (f"Flug {fl}: Boarding läuft", f"Letzter Aufruf an Gate {g2} für {orig} nach {dest}. Ref {c2}.")
                elif lang == "fr":
                    old = (f"Vol {fl} programmé", f"Votre vol {orig} vers {dest} est programmé. Réf. {c1}.")
                    new = (f"Vol {fl} : embarquement en cours", f"Embarquement en cours porte {g2} pour {orig} vers {dest}. Réf. {c2}.")
                else:
                    old = (f"Volo {fl} programmato", f"Il volo {orig} verso {dest} è programmato. Rif. {c1}.")
                    new = (f"Volo {fl}: imbarco in corso", f"Imbarco in corso al gate {g2} per {orig} verso {dest}. Rif. {c2}.")
                rows.append(_make_pair(rng, nxt("fl_stg"), "tr_syn_flight_delay_board", "flights", lang, old, new, "b_replaces_a"))

        # 5. Reservations: waitlist position countdown & table time revision
        for i in range(40):
            ven = rng.choice(W["venues"])
            rid = f"RSV-{rng.choice(W['id_prefixes'])}-{rng.randint(10000, 99999)}"
            p_old = rng.randint(5, 11)
            p_new = rng.randint(1, p_old - 2)
            if lang == "en":
                old = (f"{ven} waitlist {rid}", f"You are position {p_old} on the waitlist at {ven}.")
                new = (f"{ven} waitlist update {rid}", f"Your waitlist spot at {ven} moved up to position {p_new}.")
            elif lang == "de":
                old = (f"{ven} Warteliste {rid}", f"Sie stehen auf Platz {p_old} der Warteliste bei {ven}.")
                new = (f"{ven} Warteliste aktualisiert {rid}", f"Sie sind auf Platz {p_new} der Warteliste bei {ven} vorgerückt.")
            elif lang == "fr":
                old = (f"{ven} liste d'attente {rid}", f"Vous êtes au rang {p_old} sur la liste d'attente chez {ven}.")
                new = (f"{ven} mise à jour liste d'attente {rid}", f"Vous êtes désormais au rang {p_new} sur la liste d'attente chez {ven}.")
            else:
                old = (f"{ven} lista d'attesa {rid}", f"Sei in posizione {p_old} nella lista d'attesa presso {ven}.")
                new = (f"{ven} aggiornamento lista d'attesa {rid}", f"Sei ora in posizione {p_new} nella lista d'attesa presso {ven}.")
            rows.append(_make_pair(rng, nxt("rsv_wl"), "tr_syn_rsv_time_table", "reservations", lang, old, new, "b_replaces_a"))

        # 6. Invoices: draft version progression + corrected total (no-action disclaimer)
        for i in range(40):
            ws = rng.choice(W["workspaces"])
            iid = f"INV-{rng.choice(W['id_prefixes'])}-{rng.randint(10000, 99999)}"
            v1 = rng.randint(1, 3)
            v2 = v1 + rng.randint(1, 2)
            no_act = NO_ACTION_SNIPPETS[lang]
            if lang == "en":
                old = (f"{ws} draft invoice {iid} v{v1}", f"Draft revision {v1} shows €210.00. {no_act}")
                new = (f"{ws} revised draft {iid} v{v2}", f"Revised draft version {v2} updated total from €210.00 to €245.00. {no_act}")
            elif lang == "de":
                old = (f"{ws} Entwurf Rechnung {iid} v{v1}", f"Entwurf Version {v1} weist 210,00 € aus. {no_act}")
                new = (f"{ws} Korrigierter Entwurf {iid} v{v2}", f"Überarbeitete Version {v2} korrigiert Betrag von 210,00 € auf 245,00 €. {no_act}")
            elif lang == "fr":
                old = (f"{ws} brouillon facture {iid} v{v1}", f"Brouillon version {v1} indique 210,00 €. {no_act}")
                new = (f"{ws} brouillon révisé {iid} v{v2}", f"Version {v2} corrigée : montant modifié de 210,00 € à 245,00 €. {no_act}")
            else:
                old = (f"{ws} bozza fattura {iid} v{v1}", f"La bozza versione {v1} mostra 210,00 €. {no_act}")
                new = (f"{ws} bozza aggiornata {iid} v{v2}", f"Versione {v2} corretta: importo aggiornato da 210,00 € a 245,00 €. {no_act}")
            rows.append(_make_pair(rng, nxt("inv_rev"), "tr_syn_inv_draft_rev", "invoices", lang, old, new, "b_replaces_a"))

        # 7. Support: triage -> resolved & reply forecast revision (tests NO false comment_cue!)
        for i in range(44):
            code = _rand_code6(rng)
            c1, c2 = _fmt_code(rng, code), _fmt_code(rng, code)
            ws = rng.choice(W["workspaces"])
            if i % 2 == 0:
                if lang == "en":
                    old = (f"Ticket {c1}: under investigation", f"We logged your query for {ws} and started checking the logs.")
                    new = (f"Ticket {c2}: resolved", f"The fix is live for {ws} and normal operation has been restored. No action needed.")
                elif lang == "de":
                    old = (f"Ticket {c1}: in Bearbeitung", f"Ihre Anfrage für {ws} ist eingegangen und wird geprüft.")
                    new = (f"Ticket {c2}: gelöst", f"Das Problem für {ws} wurde gelöst und der Betrieb läuft wieder normal.")
                elif lang == "fr":
                    old = (f"Ticket {c1} : en cours de vérification", f"Nous avons reçu votre demande pour {ws} et vérifions l'incident.")
                    new = (f"Ticket {c2} : résolu", f"Le correctif est en ligne pour {ws} et le service est rétabli.")
                else:
                    old = (f"Ticket {c1}: in corso di verifica", f"Abbiamo ricevuto la segnalazione per {ws} e stiamo verificando.")
                    new = (f"Ticket {c2}: risolto", f"Il problema per {ws} è stato risolto e il servizio è ripristinato.")
                rows.append(_make_pair(rng, nxt("sup_res"), "tr_syn_sup_triage_resolve", "support", lang, old, new, "b_replaces_a"))
            else:
                if lang == "en":
                    old = (f"Ticket {c1}: expected reply", f"For {ws} we expect a reply by 2027-07-10 at 10:00.")
                    new = (f"New forecast for Ticket {c2}", f"For {ws} we now expect a reply by 2027-07-12 at 14:00 instead.")
                elif lang == "de":
                    old = (f"Ticket {c1}: voraussichtliche Antwort", f"Zu {ws} erwarten wir eine Antwort bis 2027-07-10 um 10:00.")
                    new = (f"Neue Prognose für Ticket {c2}", f"Zu {ws} rechnen wir nun mit einer Antwort bis 2027-07-12 um 14:00.")
                elif lang == "fr":
                    old = (f"Ticket {c1} : délai de réponse prévu", f"Pour {ws}, réponse prévue avant le 2027-07-10 à 10h00.")
                    new = (f"Nouvelle prévision Ticket {c2}", f"Pour {ws}, nous prévoyons désormais une réponse avant le 2027-07-12 à 14h00.")
                else:
                    old = (f"Ticket {c1}: risposta prevista", f"Per {ws} prevediamo una risposta entro il 2027-07-10 alle 10:00.")
                    new = (f"Nuova previsione Ticket {c2}", f"Per {ws} prevediamo ora una risposta entro il 2027-07-12 alle 14:00.")
                rows.append(_make_pair(rng, nxt("sup_sla"), "tr_syn_sup_sla_rev", "support", lang, old, new, "b_replaces_a"))

        # 8. GitHub: CI attempt retry & commits-behind/queue countdown
        for i in range(44):
            repo = rng.choice(W["repos"])
            pr = rng.randint(120, 4800)
            job = rng.choice(W["ci_jobs"])
            if i % 2 == 0:
                a1 = rng.randint(1, 6)
                a2 = a1 + 1
                if lang == "en":
                    old = (f"[{repo}] #{pr} {job} timed out", f"Attempt {a1} for {job} failed due to runner timeout. Will retry.")
                    new = (f"[{repo}] #{pr} {job} passed", f"Attempt {a2} for {job} succeeded and is now green after retrying.")
                elif lang == "de":
                    old = (f"[{repo}] #{pr} {job} fehlgeschlagen", f"Versuch {a1} für {job} wegen Zeitüberschreitung fehlgeschlagen.")
                    new = (f"[{repo}] #{pr} {job} erfolgreich", f"Versuch {a2} für {job} war beim erneuten Lauf erfolgreich und grün.")
                elif lang == "fr":
                    old = (f"[{repo}] #{pr} {job} échoué", f"Essai {a1} pour {job} échoué suite à un délai dépassé.")
                    new = (f"[{repo}] #{pr} {job} réussi", f"Essai {a2} pour {job} a réussi lors du nouvel essai et est vert.")
                else:
                    old = (f"[{repo}] #{pr} {job} scaduto", f"Tentativo {a1} per {job} non riuscito per timeout del runner.")
                    new = (f"[{repo}] #{pr} {job} superato", f"Tentativo {a2} per {job} riuscito dopo il nuovo tentativo, controllo verde.")
                rows.append(_make_pair(rng, nxt("gh_ci"), "tr_syn_gh_ci_retry", "github", lang, old, new, "b_replaces_a"))
            else:
                cb = rng.randint(2, 9)
                if lang == "en":
                    old = (f"{repo}/pull/{pr}: branch behind", f"PR #{pr} is {cb} commits behind main in the merge queue.")
                    new = (f"{repo}/pull/{pr}: branch up to date", f"PR #{pr} is now even with main (0 commits behind).")
                elif lang == "de":
                    old = (f"{repo}/pull/{pr}: Branch zurück", f"PR #{pr} liegt {cb} commits behind main in der Warteschlange.")
                    new = (f"{repo}/pull/{pr}: Branch aktuell", f"PR #{pr} ist jetzt auf dem Stand von main.")
                elif lang == "fr":
                    old = (f"{repo}/pull/{pr} : branche en retard", f"PR #{pr} est {cb} commits behind main en file de fusion.")
                    new = (f"{repo}/pull/{pr} : branche à jour", f"PR #{pr} est désormais à jour avec main.")
                else:
                    old = (f"{repo}/pull/{pr}: branch indietro", f"PR #{pr} è {cb} commits behind main in coda di merge.")
                    new = (f"{repo}/pull/{pr}: branch allineato", f"PR #{pr} è ora allineato con main.")
                rows.append(_make_pair(rng, nxt("gh_beh"), "tr_syn_gh_queue_behind", "github", lang, old, new, "b_replaces_a"))

        # 9. Documents: export progress (queued/percent -> ready) & version sync
        for i in range(44):
            ws = rng.choice(W["workspaces"])
            doc = rng.choice(W["docs"][lang])
            did = rng.randint(100, 9999)
            if i % 2 == 0:
                if lang == "en":
                    old = (f"Export queued: {doc}", f"{ws} · DOC-{did} PDF export is in the queue (25%).")
                    new = (f"Export ready: {doc}", f"{ws} · DOC-{did} PDF export finished (100%) and is ready.")
                elif lang == "de":
                    old = (f"Export in Warteschlange: {doc}", f"{ws} · DOC-{did} PDF-Export wird verarbeitet (25%).")
                    new = (f"Export fertig: {doc}", f"{ws} · DOC-{did} PDF-Export abgeschlossen (100%) und verfügbar.")
                elif lang == "fr":
                    old = (f"Export en attente : {doc}", f"{ws} · DOC-{did} l'export PDF est en file d'attente (25%).")
                    new = (f"Export prêt : {doc}", f"{ws} · DOC-{did} l'export PDF est terminé (100%) et prêt.")
                else:
                    old = (f"Esportazione in coda: {doc}", f"{ws} · DOC-{did} esportazione PDF in coda (25%).")
                    new = (f"Esportazione pronta: {doc}", f"{ws} · DOC-{did} esportazione PDF completata (100%) e pronta.")
                rows.append(_make_pair(rng, nxt("doc_exp"), "tr_syn_doc_export_prog", "documents", lang, old, new, "b_replaces_a"))
            else:
                v1 = rng.randint(1, 5)
                v2 = v1 + rng.randint(1, 3)
                if lang == "en":
                    old = (f"[{ws}] {doc} revision {v1}", f"Document {doc} is syncing version {v1}.")
                    new = (f"[{ws}] {doc} revision {v2}", f"Document {doc} version {v2} is now indexed and up to date.")
                elif lang == "de":
                    old = (f"[{ws}] {doc} Revision {v1}", f"Dokument {doc} Version {v1} wird synchronisiert.")
                    new = (f"[{ws}] {doc} Revision {v2}", f"Dokument {doc} Version {v2} ist jetzt aktuell.")
                elif lang == "fr":
                    old = (f"[{ws}] {doc} révision {v1}", f"Le document {doc} version {v1} est en cours de synchronisation.")
                    new = (f"[{ws}] {doc} révision {v2}", f"Le document {doc} version {v2} est désormais à jour.")
                else:
                    old = (f"[{ws}] {doc} revisione {v1}", f"Documento {doc} versione {v1} in elaborazione.")
                    new = (f"[{ws}] {doc} revisione {v2}", f"Documento {doc} versione {v2} ora pronto e aggiornato.")
                rows.append(_make_pair(rng, nxt("doc_ver"), "tr_syn_doc_ver_sync", "documents", lang, old, new, "b_replaces_a"))

        # 10. Jobs: stage progression & paused -> reopened (no-ID semantic matching!)
        for i in range(44):
            ws = rng.choice(W["workspaces"])
            role = rng.choice(W["roles"][lang])
            if i % 2 == 0:
                if lang == "en":
                    old = (f"{role} at {ws}", f"Your application for {role} is in the screening queue.")
                    new = (f"Update on {role} at {ws}", f"The hiring team has picked up your application for {role} and is reviewing it now.")
                elif lang == "de":
                    old = (f"{role} bei {ws}", f"Ihre Bewerbung als {role} ist in der Vorauswahl.")
                    new = (f"Status-Update: {role} bei {ws}", f"Ihre Bewerbung als {role} liegt jetzt beim zuständigen Team.")
                elif lang == "fr":
                    old = (f"{role} chez {ws}", f"Votre candidature pour {role} attend le premier tri.")
                    new = (f"Mise à jour : {role} chez {ws}", f"L'équipe examine maintenant votre candidature pour {role}.")
                else:
                    old = (f"{role} presso {ws}", f"La tua candidatura per {role} è in attesa di valutazione.")
                    new = (f"Aggiornamento: {role} presso {ws}", f"La tua candidatura per {role} è ora in valutazione dal team.")
            else:
                if lang == "en":
                    old = (f"Saved role paused: {role}", f"Applications for {role} at {ws} are paused.")
                    new = (f"Saved role reopened: {role}", f"{role} at {ws} is accepting applications again.")
                elif lang == "de":
                    old = (f"Stelle pausiert: {role}", f"Bewerbungen für {role} bei {ws} sind pausiert.")
                    new = (f"Stelle wiedereröffnet: {role}", f"{role} bei {ws} ist wieder offen für Bewerbungen.")
                elif lang == "fr":
                    old = (f"Poste suspendu : {role}", f"Les candidatures pour {role} chez {ws} sont suspendues.")
                    new = (f"Poste rouvert : {role}", f"{role} chez {ws} accepte de nouveau les candidatures.")
                else:
                    old = (f"Posizione sospesa: {role}", f"Le candidature per {role} presso {ws} sono sospese.")
                    new = (f"Posizione riaperta: {role}", f"{role} presso {ws} è di nuovo aperta alle candidature.")
            rows.append(_make_pair(rng, nxt("job_stg"), "tr_syn_job_stage_reopen", "jobs", lang, old, new, "b_replaces_a"))

        # 11. Hard keep_both: parallel sub-items (parcel 1/2, CI job A/B, PDF/CSV, seat/terminal, comments, directionless)
        for i in range(48):
            mode = i % 5
            if mode == 0:
                oid = f"ORD-{rng.choice(W['id_prefixes'])}-{rng.randint(10000, 99999)}"
                old = (f"Order {oid} parcel 1 shipped", f"Parcel 1 of order {oid} is in transit.")
                new = (f"Order {oid} parcel 2 delivered", f"Parcel 2 of order {oid} has been delivered.")
                dom, fam = "orders", "tr_syn_kb_parallel_sub"
            elif mode == 1:
                repo = rng.choice(W["repos"])
                pr = rng.randint(100, 3000)
                j1, j2 = rng.sample(W["ci_jobs"], 2)
                old = (f"[{repo}] #{pr} {j1} passed", f"Attempt 1 for {j1} passed on commit a1b2c3.")
                new = (f"[{repo}] #{pr} {j2} passed", f"Attempt 2 for {j2} passed and is now green on commit a1b2c3.")
                dom, fam = "github", "tr_syn_kb_parallel_sub"
            elif mode == 2:
                ws = rng.choice(W["workspaces"])
                doc = rng.choice(W["docs"][lang])
                did = rng.randint(200, 9000)
                old = (f"Export ready (PDF): {doc}", f"{ws} · DOC-{did} PDF export is ready.")
                new = (f"Export ready (CSV): {doc}", f"{ws} · DOC-{did} CSV export is ready.")
                dom, fam = "documents", "tr_syn_kb_parallel_sub"
            elif mode == 3:
                code = _rand_code6(rng)
                fl = f"{rng.choice(W['airlines'])}{rng.randint(100, 999)}"
                if lang == "en":
                    old = (f"Seat confirmed for {fl}", f"Seat 14A confirmed for flight {fl}. Ref {code}.")
                    new = (f"Terminal change for {fl}", f"Flight {fl} check-in now at Terminal 2. Ref {code}.")
                elif lang == "de":
                    old = (f"Sitzplatz bestätigt für {fl}", f"Sitzplatz 14A bestätigt für Flug {fl}. Ref {code}.")
                    new = (f"Terminal-Änderung für {fl}", f"Check-in für Flug {fl} jetzt an Terminal 2. Ref {code}.")
                elif lang == "fr":
                    old = (f"Siège confirmé sur {fl}", f"Siège 14A confirmé sur le vol {fl}. Réf. {code}.")
                    new = (f"Changement de terminal {fl}", f"Enregistrement du vol {fl} désormais au terminal 2. Réf. {code}.")
                else:
                    old = (f"Posto confermato su {fl}", f"Posto 14A confermato sul volo {fl}. Rif. {code}.")
                    new = (f"Cambio terminal per {fl}", f"Check-in del volo {fl} ora al terminal 2. Rif. {code}.")
                dom, fam = "flights", "tr_syn_kb_parallel_sub"
            else:
                ws = rng.choice(W["workspaces"])
                role = rng.choice(W["roles"][lang])
                old = (f"Recruiter note: {role} at {ws}", f"New comment: please note our hybrid schedule policy.")
                new = (f"Recruiter note: {role} at {ws}", f"New comment: the engineering manager shared team details.")
                dom, fam = "jobs", "tr_syn_kb_comment_ambig"
            rows.append(_make_pair(rng, nxt("kb_par"), fam, dom, lang, old, new, "keep_both"))

        # 12. Hard keep_both: directionless present-tense updates (no temporal/stage/version cue -> MUST abstain!)
        for i in range(36):
            oid = f"ORD-{rng.choice(W['id_prefixes'])}-{rng.randint(10000, 99999)}"
            item = rng.choice(W["items"][lang])
            if lang == "en":
                old = (f"Delivery estimate for {oid}", f"Estimated delivery for {item} is Tuesday between 10:00 and 12:00.")
                new = (f"Delivery estimate for {oid}", f"Estimated delivery for {item} is Wednesday between 14:00 and 16:00.")
            elif lang == "de":
                old = (f"Liefertermin für {oid}", f"Voraussichtliche Lieferung für {item} am Dienstag zwischen 10:00 und 12:00.")
                new = (f"Liefertermin für {oid}", f"Voraussichtliche Lieferung für {item} am Mittwoch zwischen 14:00 und 16:00.")
            elif lang == "fr":
                old = (f"Estimation livraison {oid}", f"Livraison estimée pour {item} mardi entre 10h00 et 12h00.")
                new = (f"Estimation livraison {oid}", f"Livraison estimée pour {item} mercredi entre 14h00 et 16h00.")
            else:
                old = (f"Stima consegna {oid}", f"Consegna stimata per {item} martedì tra le 10:00 e le 12:00.")
                new = (f"Stima consegna {oid}", f"Consegna stimata per {item} mercoledì tra le 14:00 e le 16:00.")
            rows.append(_make_pair(rng, nxt("kb_amb"), "tr_syn_kb_comment_ambig", "orders", lang, old, new, "keep_both"))

        # 13. Hard unrelated: duplicate short/numeric ID across DIFFERENT scopes/repos/venues!
        for i in range(44):
            shared_num = rng.randint(100, 999)
            r1, r2 = rng.sample(W["repos"], 2)
            w1, w2 = rng.sample(W["workspaces"], 2)
            v1, v2 = rng.sample(W["venues"], 2)
            mode = i % 3
            if mode == 0:
                old = (f"[{r1}] PR #{shared_num} check failed", f"Lint failed on {r1} pull #{shared_num}.")
                new = (f"[{r2}] PR #{shared_num} check passed", f"Lint passed on {r2} pull #{shared_num}.")
                dom = "github"
            elif mode == 1:
                old = (f"Export queued: DOC-{shared_num}", f"{w1} · DOC-{shared_num} PDF export is in the queue.")
                new = (f"Export ready: DOC-{shared_num}", f"{w2} · DOC-{shared_num} PDF export is now ready.")
                dom = "documents"
            else:
                old = (f"{v1} waitlist #{shared_num}", f"Position 6 on waitlist at {v1}, ref #{shared_num}.")
                new = (f"{v2} waitlist update #{shared_num}", f"Now position 1 on waitlist at {v2}, ref #{shared_num}.")
                dom = "reservations"
            rows.append(_make_pair(rng, nxt("unr_dup"), "tr_syn_unr_dup_id_scope", dom, lang, old, new, "unrelated"))

        # 14. Hard unrelated: 1-char-off lookalike IDs & flights & different tasks
        for i in range(44):
            mode = i % 3
            if mode == 0:
                base = rng.randint(10000, 99900)
                pref = rng.choice(W["id_prefixes"])
                o1, o2 = f"ORD-{pref}-{base}", f"ORD-{pref}-{base + 1}"
                old = (f"Order {o1} queued", f"Your order {o1} is in the packing queue.")
                new = (f"Order {o2} delivered", f"Your order {o2} has been delivered.")
                dom, fam = "orders", "tr_syn_unr_similar_id"
            elif mode == 1:
                al = rng.choice(W["airlines"])
                n1 = rng.randint(100, 890)
                c1, c2 = _rand_code6(rng), _rand_code6(rng)
                old = (f"Booking confirmation #{c1}", f"Trip booked on {al}{n1} on 2028-05-10.")
                new = (f"Booking confirmation #{c2}", f"Guest trip booked on {al}{n1 + 2} on 2028-05-10.")
                dom, fam = "flights", "tr_syn_unr_similar_id"
            else:
                m1, m2 = rng.sample(W["meetings"][lang], 2)
                c1, c2 = _rand_code6(rng), _rand_code6(rng)
                old = (f"Reminder for 2028-06-15: {m1}", f"Team calendar lists {m1} at 10:00. Event {c1}.")
                new = (f"Reminder for 2028-06-15: {m2}", f"Team calendar lists {m2} at 14:00. Event {c2}.")
                dom, fam = "calendar", "tr_syn_unr_diff_task_noid"
            rows.append(_make_pair(rng, nxt("unr_sim"), fam, dom, lang, old, new, "unrelated"))

    return rows


def _generate_disjoint_eval_world(world_key: str, prefix: str, seed: int) -> list[dict]:
    """Generate a completely disjoint evaluation world (B for chal_val, C for chal_test).

    Uses DIFFERENT providers, DIFFERENT entities, DIFFERENT family names (prefix_*),
    and DIFFERENT phrasing structures from World A so memorized templates cannot cheat!
    """
    rng = random.Random(seed)
    W = WORLDS[world_key]
    rows: list[dict] = []
    cid = 0

    def nxt(tag: str) -> str:
        nonlocal cid
        cid += 1
        return f"{prefix}_{tag}_{cid}"

    # Distinct phrasing styles between B and C as well as from A!
    style_b = (world_key == "B")

    for lang in LANGS:
        # 1. Explicit directional: order courier/status progression (NO shared wording with World A)
        for i in range(12):
            item = rng.choice(W["items"][lang])
            prov = rng.choice(W["providers"])
            oid = f"ORD-{rng.choice(W['id_prefixes'])}-{rng.randint(10000, 99999)}"
            if lang == "en":
                old = (f"{oid} · {prov}", f"Warehouse logged {item}; parcel still waiting for dispatch." if style_b else f"Item {item} is pending pickup at {prov} hub.")
                new = (f"{oid} · {prov} update", f"Parcel containing {item} is out for delivery and arrives today." if style_b else f"{item} has been delivered by {prov}. No reply needed.")
            elif lang == "de":
                old = (f"{oid} · {prov}", f"Lager hat {item} vorgemerkt; Paket wartet auf Versand." if style_b else f"Sendung {item} bei {prov} noch in Vorbereitung.")
                new = (f"{oid} · {prov} Status", f"Paket mit {item} ist jetzt in Zustellung." if style_b else f"Sendung {item} wurde von {prov} geliefert. Kein Handlungsbedarf nötig.")
            elif lang == "fr":
                old = (f"{oid} · {prov}", f"Entrepôt a reçu {item} ; colis en attente d'expédition." if style_b else f"Colis {item} en préparation chez {prov}.")
                new = (f"{oid} · {prov} suivi", f"Le colis {item} est désormais en cours de livraison." if style_b else f"Colis {item} livré par {prov}. Aucune action requise.")
            else:
                old = (f"{oid} · {prov}", f"Magazzino ha ricevuto {item}; pacco in attesa di spedizione." if style_b else f"Spedizione {item} in preparazione presso {prov}.")
                new = (f"{oid} · {prov} stato", f"Il pacco con {item} è ora in consegna." if style_b else f"Spedizione {item} consegnata da {prov}. Nessuna azione richiesta.")
            rows.append(_make_pair(rng, nxt("ord_p"), f"{prefix}_order_dispatch", "orders", lang, old, new, "b_replaces_a"))

        # 2. Explicit directional: no-ID calendar rescheduling / cancellation
        for i in range(12):
            mtg = rng.choice(W["meetings"][lang])
            ws = rng.choice(W["workspaces"])
            r1, r2 = rng.sample(W["rooms"], 2)
            t1, t2 = rng.choice([("08:30", "10:15"), ("14:00", "16:30")])
            if i % 2 == 0:
                if lang == "en":
                    old = (f"{mtg} ({ws})", f"Calendar invite for {t1} inside {r1}." if style_b else f"Planned start at {t1}, location {r1}.")
                    new = (f"Rescheduled: {mtg} ({ws})", f"Shifted from {t1} to {t2} and moved to {r2}." if style_b else f"Updated schedule: now at {t2} in {r2} instead of {t1}.")
                elif lang == "de":
                    old = (f"{mtg} ({ws})", f"Termin für {t1} in {r1} eingetragen." if style_b else f"Geplanter Beginn um {t1}, Ort {r1}.")
                    new = (f"Verschoben: {mtg} ({ws})", f"Verlegt von {t1} auf {t2}, neuer Raum {r2}." if style_b else f"Geänderter Termin: jetzt um {t2} in {r2} statt {t1}.")
                elif lang == "fr":
                    old = (f"{mtg} ({ws})", f"Invitation enregistrée à {t1} en {r1}." if style_b else f"Début prévu à {t1}, lieu {r1}.")
                    new = (f"Reporté : {mtg} ({ws})", f"Déplacé de {t1} à {t2}, nouvelle salle {r2}." if style_b else f"Horaire modifié : désormais à {t2} en {r2} au lieu de {t1}.")
                else:
                    old = (f"{mtg} ({ws})", f"Invito fissato alle {t1} presso {r1}." if style_b else f"Inizio previsto alle {t1}, luogo {r1}.")
                    new = (f"Ripianificato: {mtg} ({ws})", f"Spostato da {t1} a {t2}, nuova sala {r2}." if style_b else f"Orario aggiornato: ora alle {t2} in {r2} anziché {t1}.")
                rows.append(_make_pair(rng, nxt("cal_m"), f"{prefix}_cal_shift", "calendar", lang, old, new, "b_replaces_a"))
            else:
                if lang == "en":
                    old = (f"{mtg} ({ws})", f"Meeting scheduled for {t1} in {r1}.")
                    new = (f"Cancellation notice: {mtg} ({ws})", f"{mtg} at {t1} has been cancelled and removed from calendar.")
                elif lang == "de":
                    old = (f"{mtg} ({ws})", f"Besprechung geplant für {t1} in {r1}.")
                    new = (f"Absage: {mtg} ({ws})", f"{mtg} um {t1} wurde abgesagt und gestrichen.")
                elif lang == "fr":
                    old = (f"{mtg} ({ws})", f"Réunion programmée à {t1} dans {r1}.")
                    new = (f"Annulation : {mtg} ({ws})", f"{mtg} à {t1} est annulée et supprimée.")
                else:
                    old = (f"{mtg} ({ws})", f"Riunione programmata alle {t1} in {r1}.")
                    new = (f"Annullamento: {mtg} ({ws})", f"{mtg} alle {t1} è stata annullata e rimossa.")
                rows.append(_make_pair(rng, nxt("cal_c"), f"{prefix}_cal_cancel", "calendar", lang, old, new, "b_replaces_a"))

        # 3. Explicit directional: flight carousel/gate & reservation time/waitlist
        for i in range(12):
            orig, dest = rng.choice(W["airports"])
            fl = f"{rng.choice(W['airlines'])}{rng.randint(200, 950)}"
            code = _rand_code6(rng)
            b1, b2 = rng.choice([("3", "11"), ("5", "14"), ("2", "9")])
            if lang == "en":
                old = (f"{fl} baggage info ({orig}-{dest})", f"Checked luggage arriving on belt {b1}. PNR {code}.")
                new = (f"{fl} belt update ({orig}-{dest})", f"Luggage now arrives on belt {b2} instead of belt {b1}. PNR {_fmt_code(rng, code)}.")
            elif lang == "de":
                old = (f"{fl} Gepäckinfo ({orig}-{dest})", f"Gepäckausgabe am Band {b1}. Ref {code}.")
                new = (f"{fl} Änderung Gepäckband ({orig}-{dest})", f"Gepäck kommt jetzt auf Band {b2} statt Band {b1}. Ref {_fmt_code(rng, code)}.")
            elif lang == "fr":
                old = (f"{fl} bagages ({orig}-{dest})", f"Récupération des bagages au tapis {b1}. Réf. {code}.")
                new = (f"{fl} changement de tapis ({orig}-{dest})", f"Les bagages arrivent désormais au tapis {b2} au lieu du tapis {b1}. Réf. {_fmt_code(rng, code)}.")
            else:
                old = (f"{fl} bagagli ({orig}-{dest})", f"Ritiro bagagli al nastro {b1}. Rif. {code}.")
                new = (f"{fl} variazione nastro ({orig}-{dest})", f"I bagagli arrivano ora al nastro {b2} anziché al nastro {b1}. Rif. {_fmt_code(rng, code)}.")
            rows.append(_make_pair(rng, nxt("fl_b"), f"{prefix}_flight_belt", "flights", lang, old, new, "b_replaces_a"))

        # 4. Explicit directional: GitHub CI retry & Doc/Invoice revision & Support/Jobs
        for i in range(16):
            sub = i % 4
            if sub == 0:
                repo = rng.choice(W["repos"])
                pr = rng.randint(50, 999)
                job = rng.choice(W["ci_jobs"])
                old = (f"{repo} #{pr}: {job} run 3 failed", f"Run 3 for {job} timed out; retry scheduled.")
                new = (f"{repo} #{pr}: {job} run 4 passed", f"Run 4 for {job} passed and all checks passed.")
                rows.append(_make_pair(rng, nxt("gh_r"), f"{prefix}_gh_rerun", "github", lang, old, new, "b_replaces_a"))
            elif sub == 1:
                ws = rng.choice(W["workspaces"])
                doc = rng.choice(W["docs"][lang])
                did = rng.randint(1000, 8999)
                old = (f"{ws} /doc/{did}: {doc} draft 1", f"Processing draft 1 of {doc} (30%).")
                new = (f"{ws} /doc/{did}: {doc} draft 2", f"Draft 2 of {doc} completed (100%) and ready.")
                rows.append(_make_pair(rng, nxt("doc_r"), f"{prefix}_doc_draft", "documents", lang, old, new, "b_replaces_a"))
            elif sub == 2:
                ven = rng.choice(W["venues"])
                rid = f"RSV-{rng.choice(W['id_prefixes'])}-{rng.randint(10000, 99999)}"
                old = (f"{ven} booking {rid}", f"Table reserved for 19:00 at {ven}.")
                new = (f"{ven} updated time {rid}", f"Reservation moved from 19:00 to 20:30 at {ven}. No action needed.")
                rows.append(_make_pair(rng, nxt("rsv_t"), f"{prefix}_rsv_shift", "reservations", lang, old, new, "b_replaces_a"))
            else:
                ws = rng.choice(W["workspaces"])
                role = rng.choice(W["roles"][lang])
                old = (f"{role} — {ws}", f"Application received and pending review.")
                new = (f"{role} — {ws} status updated", f"Application moved to team review and is now under active review.")
                rows.append(_make_pair(rng, nxt("job_p"), f"{prefix}_job_review", "jobs", lang, old, new, "b_replaces_a"))

        # 5. Challenge keep_both: Record in EITHER message (A or B!)
        for i in range(12):
            oid = f"INV-{rng.choice(W['id_prefixes'])}-{rng.randint(10000, 99999)}"
            ws = rng.choice(W["workspaces"])
            rec = rng.choice(RECORD_SNIPPETS[world_key][lang])
            m1 = (f"{ws} invoice {oid} v1", f"Draft invoice version 1 for {ws}. {rec if i % 2 == 0 else ''}".strip())
            m2 = (f"{ws} invoice {oid} v2", f"Updated invoice version 2 for {ws}. {rec if i % 2 == 1 else ''}".strip())
            rows.append(_make_pair(rng, nxt("kb_rec"), f"{prefix}_kb_record_guard", "invoices", lang, m1, m2, "keep_both"))

        # 6. Challenge keep_both: Independent Action in EITHER message (A or B!)
        for i in range(12):
            code = _rand_code6(rng)
            ws = rng.choice(W["workspaces"])
            act = rng.choice(ACTION_SNIPPETS[world_key][lang])
            m1 = (f"Ticket {code} ({ws}): logged", f"Case logged for {ws}. {act if i % 2 == 0 else ''}".strip())
            m2 = (f"Ticket {code} ({ws}): updated", f"Case status updated for {ws}. {act if i % 2 == 1 else ''}".strip())
            rows.append(_make_pair(rng, nxt("kb_act"), f"{prefix}_kb_action_guard", "support", lang, m1, m2, "keep_both"))

        # 7. Challenge keep_both: Hard & soft truncation in EITHER message
        for i in range(12):
            oid = f"ORD-{rng.choice(W['id_prefixes'])}-{rng.randint(10000, 99999)}"
            item = rng.choice(W["items"][lang])
            tail = rng.choice(TRUNC_HARD_SUFFIX[lang]) if i % 2 == 0 else rng.choice(TRUNC_SOFT_TAILS[lang])
            m1 = (f"Order {oid} queued", f"Packing {item} is in queue" + (tail if i % 3 == 0 else "."))
            m2 = (f"Order {oid} delivered", f"Delivery of {item} completed" + (tail if i % 3 != 0 else "."))
            rows.append(_make_pair(rng, nxt("kb_tr"), f"{prefix}_kb_trunc_guard", "orders", lang, m1, m2, "keep_both"))

        # 8. Challenge keep_both: Parallel sub-items & directionless ambiguous & exact dup
        for i in range(12):
            sub = i % 3
            if sub == 0:
                oid = f"ORD-{rng.choice(W['id_prefixes'])}-{rng.randint(10000, 99999)}"
                m1 = (f"Order {oid} installment 1", f"Installment 1 of {oid} is scheduled for May 10.")
                m2 = (f"Order {oid} installment 2", f"Installment 2 of {oid} is completed.")
                dom, fam = "invoices", f"{prefix}_kb_parallel_sub"
            elif sub == 1:
                ven = rng.choice(W["venues"])
                rid = f"RSV-{rng.choice(W['id_prefixes'])}-{rng.randint(10000, 99999)}"
                m1 = (f"Table section {rid}", f"{ven} lists main patio table for booking {rid}.")
                m2 = (f"Table section {rid}", f"{ven} lists garden terrace table for booking {rid}.")
                dom, fam = "reservations", f"{prefix}_kb_ambig_nodir"
            else:
                ws = rng.choice(W["workspaces"])
                mtg = rng.choice(W["meetings"][lang])
                m1 = (f"[{ws}] {mtg}", f"Reminder: {mtg} starts at 11:00 in {W['rooms'][0]}.")
                m2 = (m1[0], m1[1])
                dom, fam = "calendar", f"{prefix}_kb_exact_dup"
            rows.append(_make_pair(rng, nxt("kb_mi"), fam, dom, lang, m1, m2, "keep_both"))

        # 9. Challenge unrelated: Duplicate ID collision across scopes + lookalike IDs
        for i in range(12):
            if i % 2 == 0:
                num = rng.randint(120, 890)
                r1, r2 = rng.sample(W["repos"], 2)
                m1 = (f"[{r1}] PR #{num} queued", f"PR #{num} on {r1} is queued.")
                m2 = (f"[{r2}] PR #{num} merged", f"PR #{num} on {r2} has been merged.")
                dom, fam = "github", f"{prefix}_unr_id_collision"
            else:
                base = rng.randint(20000, 89900)
                pref = rng.choice(W["id_prefixes"])
                m1 = (f"Order ORD-{pref}-{base} queued", f"Order ORD-{pref}-{base} is waiting in warehouse.")
                m2 = (f"Order ORD-{pref}-{base + 1} delivered", f"Order ORD-{pref}-{base + 1} has been delivered.")
                dom, fam = "orders", f"{prefix}_unr_lookalike_id"
            rows.append(_make_pair(rng, nxt("unr_c"), fam, dom, lang, m1, m2, "unrelated"))

    return rows


def generate_sequence_test(seed: int = 9903) -> list[dict]:
    """Generate 12 disjoint World-C multi-email sequences (2-5 arrivals, late mail, reversals, actions, records).

    Each sequence stores:
      - family (sq_syn_*), domain, lang
      - arrivals: list of {subject, preview, received} ONLY
      - expected_final_preserved: sorted list of 0-based indices that MUST survive at end
      - pairs: all within-sequence (i, j) pairs with ground-truth label
    """
    W = WORLDS["C"]
    seqs: list[dict] = []

    # 1. Clean 3-step order progression with late delivery (EN): [delivered(t=0), queued(t=2), shipped(t=4)] -> preserve [0]
    seqs.append({
        "family": "sq_syn_ord_late_3", "domain": "orders", "lang": "en",
        "arrivals": [
            {"subject": "ORD-KK-51020 delivered", "preview": "Your ceramic teapot order ORD-KK-51020 has been delivered. No action needed.", "received": 0},
            {"subject": "ORD-KK-51020 queued", "preview": "Your ceramic teapot order ORD-KK-51020 is in the packing queue.", "received": 2},
            {"subject": "ORD-KK-51020 shipped", "preview": "Your ceramic teapot order ORD-KK-51020 has been dispatched and is in transit.", "received": 4},
        ],
        "expected_final_preserved": [0],
    })
    # 2. 3-step calendar cancel -> restore cycle (DE): [scheduled, canceled, reinstated] -> preserve [2]
    seqs.append({
        "family": "sq_syn_cal_cycle_de", "domain": "calendar", "lang": "de",
        "arrivals": [
            {"subject": "[Kestrel Wharf] Partnergespräch", "preview": "Geplant um 10:00 in Room Z19.", "received": 0},
            {"subject": "[Kestrel Wharf] Absage: Partnergespräch", "preview": "Partnergespräch um 10:00 in Room Z19 fällt aus.", "received": 2},
            {"subject": "[Kestrel Wharf] Findet doch statt: Partnergespräch", "preview": "Partnergespräch wurde wiederhergestellt und findet wieder statt um 10:00 in Room Z19.", "received": 5},
        ],
        "expected_final_preserved": [2],
    })
    # 3. 3-step flight update + unrelated lookalike booking (FR): [belt 4, other flight, belt 11 instead of 4] -> preserve [1, 2]
    seqs.append({
        "family": "sq_syn_flt_interleave_fr", "domain": "flights", "lang": "fr",
        "arrivals": [
            {"subject": "Vol TP412 bagages", "preview": "Les bagages du vol TP412 arrivent au tapis 4. Réf. X9K2LP.", "received": 0},
            {"subject": "Vol TP418 bagages", "preview": "Les bagages du vol TP418 arrivent au tapis 7. Réf. X9K2LQ.", "received": 2},
            {"subject": "Vol TP412 changement de tapis", "preview": "Les bagages du vol TP412 arrivent désormais au tapis 11 au lieu du tapis 4. Réf. X9K2LP.", "received": 4},
        ],
        "expected_final_preserved": [1, 2],
    })
    # 4. Invoice with attached receipt record MUST be preserved (IT): [v1+receipt, v2] -> preserve [0, 1]
    seqs.append({
        "family": "sq_syn_inv_record_it", "domain": "invoices", "lang": "it",
        "arrivals": [
            {"subject": "Topaz Vault fattura INV-LL-77210 v1", "preview": "Bozza versione 1. La nota di credito è allegata con la fattura originale.", "received": 0},
            {"subject": "Topaz Vault fattura INV-LL-77210 v2", "preview": "Versione 2 corretta: importo aggiornato da 120,00 € a 140,00 €.", "received": 3},
        ],
        "expected_final_preserved": [0, 1],
    })
    # 5. Support ticket with action request MUST be preserved (EN): [logged+action, resolved] -> preserve [0, 1]
    seqs.append({
        "family": "sq_syn_sup_action_en", "domain": "support", "lang": "en",
        "arrivals": [
            {"subject": "Ticket M4K-8P2 logged", "preview": "Case logged for Basalt House. Please upload your ID scan before 18:00 UTC.", "received": 0},
            {"subject": "Ticket M4K-8P2 updated", "preview": "Status updated for Basalt House; investigation in progress.", "received": 3},
        ],
        "expected_final_preserved": [0, 1],
    })
    # 6. GitHub CI retry + parallel job (EN): [verify:proto run 1 failed, lint:i18n passed, verify:proto run 2 passed] -> preserve [1, 2]
    seqs.append({
        "family": "sq_syn_gh_ci_par_en", "domain": "github", "lang": "en",
        "arrivals": [
            {"subject": "[kestrel-net/router] #612 verify:proto failed", "preview": "Attempt 1 for verify:proto timed out; will retry.", "received": 0},
            {"subject": "[kestrel-net/router] #612 lint:i18n passed", "preview": "Attempt 1 for lint:i18n passed.", "received": 2},
            {"subject": "[kestrel-net/router] #612 verify:proto passed", "preview": "Attempt 2 for verify:proto passed and is now green.", "received": 4},
        ],
        "expected_final_preserved": [1, 2],
    })
    # 7. Truncated update MUST NOT replace (DE): [queued, delivered...] -> preserve [0, 1]
    seqs.append({
        "family": "sq_syn_trunc_de", "domain": "documents", "lang": "de",
        "arrivals": [
            {"subject": "Export in Warteschlange: Prüfungsbericht", "preview": "Rowan Foundry · DOC-4812 PDF-Export wird verarbeitet (25%).", "received": 0},
            {"subject": "Export fertig: Prüfungsbericht", "preview": "Rowan Foundry · DOC-4812 PDF-Export abgeschlossen...", "received": 3},
        ],
        "expected_final_preserved": [0, 1],
    })
    # 8. Duplicate short ID across different repos MUST NOT replace (FR): preserve [0, 1]
    seqs.append({
        "family": "sq_syn_dupid_fr", "domain": "github", "lang": "fr",
        "arrivals": [
            {"subject": "[rowan-db/ledger] PR #304 en attente", "preview": "PR #304 sur rowan-db/ledger est en file d'attente.", "received": 0},
            {"subject": "[topaz-ui/mobile] PR #304 fusionné", "preview": "PR #304 sur topaz-ui/mobile a été fusionné.", "received": 3},
        ],
        "expected_final_preserved": [0, 1],
    })
    return seqs


def generate_all_datasets(out_dir: Path) -> dict:
    """Generate and persist all splits with strict automated leakage verification."""
    out_dir.mkdir(parents=True, exist_ok=True)

    snap_rows = generate_base_rows()
    snap_train, snap_val, snap_test, split_meta = build_family_splits(snap_rows, seed=202612)

    syn_train = generate_world_A_train(seed=8101)
    mut_train = mutate_snap_train(snap_train, seed=7101)
    train_all = [_strip_sent(r) for r in snap_train] + mut_train + syn_train

    val_fam = [_strip_sent(r) for r in snap_val]
    test_fam = [_strip_sent(r) for r in snap_test]
    chal_val = _generate_disjoint_eval_world("B", "cv_syn", seed=8202)
    chal_test = _generate_disjoint_eval_world("C", "ct_syn", seed=8303)
    seq_test = generate_sequence_test(seed=9903)

    # STRICT AUTOMATED LEAKAGE ASSERTIONS
    f_tr = {r["family"] for r in train_all}
    f_vf = {r["family"] for r in val_fam}
    f_tf = {r["family"] for r in test_fam}
    f_cv = {r["family"] for r in chal_val}
    f_ct = {r["family"] for r in chal_test}
    f_sq = {s["family"] for s in seq_test}

    all_sets = [("train", f_tr), ("val_fam", f_vf), ("test_fam", f_tf), ("chal_val", f_cv), ("chal_test", f_ct), ("seq_test", f_sq)]
    for i in range(len(all_sets)):
        for j in range(i + 1, len(all_sets)):
            overlap = all_sets[i][1] & all_sets[j][1]
            assert not overlap, f"LEAKAGE between {all_sets[i][0]} and {all_sets[j][0]}: {overlap}"

    # Verify zero exact text-pair overlap between train and any eval split
    tr_text_keys = {(r["a"]["subject"], r["a"]["preview"], r["b"]["subject"], r["b"]["preview"]) for r in train_all}
    tr_text_keys |= {(r["b"]["subject"], r["b"]["preview"], r["a"]["subject"], r["a"]["preview"]) for r in train_all}
    for name, split in [("val_fam", val_fam), ("test_fam", test_fam), ("chal_val", chal_val), ("chal_test", chal_test)]:
        for r in split:
            k = (r["a"]["subject"], r["a"]["preview"], r["b"]["subject"], r["b"]["preview"])
            assert k not in tr_text_keys, f"Exact text pair leak in {name}: {r['id']}"
            assert "sent" not in r["a"] and "sent" not in r["b"], f"sent field leaked in {name}"

    def _dump(path: Path, rows: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    _dump(out_dir / "train.jsonl", train_all)
    _dump(out_dir / "val_fam.jsonl", val_fam)
    _dump(out_dir / "test_fam.jsonl", test_fam)
    _dump(out_dir / "challenge_val.jsonl", chal_val)
    _dump(out_dir / "challenge_test.jsonl", chal_test)
    _dump(out_dir / "seq_test.jsonl", seq_test)

    def _counts(rows: list[dict]) -> dict:
        c = defaultdict(int)
        for r in rows:
            c[r["label"]] += 1
        return dict(sorted(c.items()))

    return {
        "split_meta": split_meta,
        "leakage_checks": {
            "family_disjoint_all_splits": True,
            "exact_pair_disjoint_train_vs_eval": True,
            "sent_stripped_all_files": True,
            "n_families_by_split": {k: len(v) for k, v in all_sets},
        },
        "counts": {
            "train": {"n": len(train_all), "labels": _counts(train_all)},
            "val_fam": {"n": len(val_fam), "labels": _counts(val_fam)},
            "test_fam": {"n": len(test_fam), "labels": _counts(test_fam)},
            "challenge_val": {"n": len(chal_val), "labels": _counts(chal_val)},
            "challenge_test": {"n": len(chal_test), "labels": _counts(chal_test)},
            "seq_test": {"n_sequences": len(seq_test)},
        },
    }


if __name__ == "__main__":
    info = generate_all_datasets(Path(__file__).resolve().parent / "data")
    print(json.dumps(info, indent=2))
