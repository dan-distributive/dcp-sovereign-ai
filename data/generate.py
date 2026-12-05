"""
@file    generate.py
         Synthetic hospital data: one year of medicine admissions at a fictional four-site network, ALC
         (alternate level of care) episodes with dated discharge barriers, and free-text discharge-planning
         notes whose barrier labels are known. No real patients, staff or facilities.
         The barrier mix differs by site and drifts by quarter, so "what is keeping ALC patients in our
         beds?" has a real answer to find.
         Usage: python3 data/generate.py [--out work/data] [--encounters 12000] [--seed 20261203]
@author  Dan Desjardins
@date    2026-12-03
"""
import argparse, csv, datetime as dt, json, os, random
import numpy as np

CODES = ["LTC", "HOMECARE", "REHAB", "HOUSING", "FAMILY", "SDM", "FINANCIAL", "EQUIPMENT",
         "TRANSPORT", "MEDICAL", "DECLINES", "OTHER", "NONE"]
ALC_CODES = CODES[:9] + ["DECLINES", "OTHER"]           # barriers that keep a patient ALC
SITES = [  # code, name, medicine beds (sum ~335 with other units omitted), base barrier weights
    ("A", "Site A (main hospital)", 210, {"LTC": 34, "HOMECARE": 18, "REHAB": 12, "HOUSING": 8, "FAMILY": 8,
                                     "SDM": 7, "FINANCIAL": 3, "EQUIPMENT": 3, "TRANSPORT": 2, "DECLINES": 3, "OTHER": 2}),
    ("B", "Site B (community hospital)", 60, {"LTC": 30, "HOMECARE": 26, "REHAB": 10, "HOUSING": 6, "FAMILY": 9,
                                 "SDM": 6, "FINANCIAL": 3, "EQUIPMENT": 4, "TRANSPORT": 2, "DECLINES": 2, "OTHER": 2}),
    ("C", "Site C (rural)", 40, {"LTC": 32, "HOMECARE": 14, "REHAB": 8, "HOUSING": 5, "FAMILY": 10,
                                "SDM": 14, "FINANCIAL": 4, "EQUIPMENT": 4, "TRANSPORT": 5, "DECLINES": 2, "OTHER": 2}),
    ("D", "Site D (rural)", 25, {"LTC": 36, "HOMECARE": 12, "REHAB": 9, "HOUSING": 7, "FAMILY": 6,
                                  "SDM": 6, "FINANCIAL": 4, "EQUIPMENT": 4, "TRANSPORT": 11, "DECLINES": 3, "OTHER": 2}),
]
# Quarterly drift (Q1..Q4 of the simulated year): home care shortage builds at sites B and A late in the year
DRIFT = {("B", "HOMECARE"): [1.0, 1.1, 1.6, 2.2], ("A", "HOMECARE"): [1.0, 1.0, 1.3, 1.6],
         ("C", "SDM"): [1.0, 1.2, 1.3, 1.3], ("D", "TRANSPORT"): [1.4, 1.0, 0.9, 1.5]}
ALC_DAYS_MEAN = {"LTC": 38, "HOMECARE": 12, "REHAB": 10, "HOUSING": 21, "FAMILY": 8, "SDM": 18,
                 "FINANCIAL": 14, "EQUIPMENT": 7, "TRANSPORT": 4, "DECLINES": 9, "OTHER": 6}

LTC_HOMES = ["Maple Lodge", "Lakeview Manor", "Hillcrest LTC", "Cedar Valley Home", "Lakeside Gardens",
             "Silver Pines", "Orchard Place", "North Shore Residence"]
REHAB_SITES = ["regional rehab", "the restorative care unit", "slow-stream rehab", "CCC", "the TCU"]
FAMILY = ["daughter", "son", "wife", "husband", "niece", "brother", "sister", "grandson"]

T = {  # barrier phrasings; {h} LTC home, {f} family member, {r} rehab site, {d} day word
    "LTC": ["LTC application submitted, awaiting bed offer. First choice {h}.",
            "Remains ALC awaiting LTC placement; crisis designation not met.",
            "HCCSS confirms LTC waitlist position unchanged, no offers this week.",
            "Bed offer from {h} expected but not received. Continue to await LTC.",
            "{F} declined offer at {h}, remains on LTC list for preferred homes.",
            "Awaiting LTC. Pt on waitlist for 3 homes incl {h}.",
            "PFC f/u with HCCSS re LTC placement - no movement on wait list.",
            "Needs 24h care, home not feasible. LTC paperwork complete, waiting on bed."],
    "HOMECARE": ["Awaiting HCCSS assessment for PSW visits before d/c home.",
                 "Home care services not yet in place; HCCSS coordinator to call back {d}.",
                 "Plan home with supports once PSW schedule confirmed by home and community care.",
                 "HCCSS unable to staff BID PSW visits in pt's area until next week.",
                 "Ready for d/c home pending home care start date. No PSW availability yet.",
                 "Awaiting HCCSS intake; referral sent {d}, not yet assessed.",
                 "D/c home delayed: home care nursing for wound care not arranged."],
    "REHAB": ["Accepted to {r}, awaiting bed.",
              "Referral to {r} sent, pending acceptance.",
              "PT recommends rehab; waitlisted for {r}.",
              "Awaiting transfer to {r}; no bed available until next week.",
              "Rehab candidate. Application to {r} under review."],
    "HOUSING": ["Pt homeless prior to admission; supportive housing application in progress.",
                "Cannot return to 3rd floor walk-up. Retirement home bed being sought.",
                "Lost apartment during admission, SW searching for housing options.",
                "No safe d/c address. Shelter not appropriate given mobility. SW following.",
                "Awaiting retirement home tour and vacancy; current home not accessible."],
    "FAMILY": ["{F} not ready to take pt home, requesting more time to arrange care.",
               "Family declines d/c plan, wants pt to stay until {f} returns from out of town.",
               "{F} reports caregiver burnout; family meeting booked {d}.",
               "{F} unable to provide care at home as planned. Plan under review with family.",
               "Family disagreement about plan, {f} wants home, others want LTC. Meeting pending."],
    "SDM": ["Capacity assessment pending; SDM not yet identified, POA documents missing.",
            "Pt lacks capacity for placement decisions. Awaiting PGT involvement, no SDM.",
            "{F} is POA but unreachable; cannot consent to LTC application at this time.",
            "Capacity assessor booked {d}. Unable to proceed with plan until completed.",
            "Conflict over who is SDM; legal advice requested by SW."],
    "FINANCIAL": ["Unable to afford retirement home; awaiting ODSP/subsidy decision.",
                  "Financial assessment for LTC basic rate reduction pending.",
                  "Pt's funds controlled by {f}, payment for placement not arranged.",
                  "Waiting on OAS/GIS paperwork before placement can proceed."],
    "EQUIPMENT": ["Awaiting hospital bed and mechanical lift delivery to home.",
                  "Ramp installation at home not complete; d/c home on hold.",
                  "Needs power wheelchair; ADP funding approval pending.",
                  "O2 concentrator for home not yet delivered. Vendor says {d}."],
    "TRANSPORT": ["Awaiting wheelchair-accessible transport, none available until {d}.",
                  "Stretcher transport to home community not booked; long distance.",
                  "No transport for d/c to remote address; family has no vehicle.",
                  "Non-urgent transfer service unavailable this week."],
    "DECLINES": ["Pt declines all d/c options offered, wants to stay in hospital.",
                 "Pt refuses LTC and refuses home care; ethics consult requested.",
                 "Pt declines rehab transfer. Team discussing options with pt."],
    "OTHER": ["Awaiting outpatient dialysis chair in home community before d/c.",
              "Pending bed at hospice; not yet available.",
              "Awaiting results of court process before d/c destination can be set."],
    "MEDICAL": ["Not ALC today: new fever, blood cultures pending, on IV abx.",
                "Medically unstable overnight, AKI worsening. D/c planning on hold.",
                "Delirium worse, now 1:1. Medical team reassessing; not ALC-ready.",
                "New O2 requirement, CXR shows pneumonia. Reverted to acute.",
                "Fall overnight with head strike, CT ordered. Hold ALC designation."],
}
RESOLVED = {  # sentences saying a barrier is no longer active (distractors)
    "SDM": ["SDM issue resolved, {f} now confirmed as POA.", "Capacity assessment completed {d}."],
    "FAMILY": ["Family now agrees with plan after meeting.", "{F} on board with d/c plan."],
    "MEDICAL": ["Medically stable x48h, cultures negative.", "Fever resolved, IV abx complete."],
    "EQUIPMENT": ["Hospital bed delivered to home {d}.", "Lift installed, equipment no longer a barrier."],
    "FINANCIAL": ["Subsidy approved.", "Funds arranged by {f}."],
    "TRANSPORT": ["Transport booked and confirmed."],
    "HOMECARE": ["HCCSS assessment done {d}, services approved."],
}
FILLER = ["VSS.", "Vitals stable.", "Ate 75% of meals.", "Ambulating with walker and 1 assist.",
          "Pain controlled on current regimen.", "Slept well overnight.", "No falls this shift.", "BM today.",
          "Skin intact, turning q2h.", "Mood pleasant, oriented x3.", "Seen by OT re ADLs.", "Seen by PT, gait unsteady.",
          "Tolerating diet.", "Voiding without difficulty.", "Bloodwork stable.", "Meds reviewed with pharmacy.",
          "Confused at times overnight, redirectable.", "Family visited.", "Afebrile.", "Requires 1 assist for transfers.",
          "Continues on current diuretic dose.", "Weight stable.", "Wound dressing changed, healing well.",
          "Sitting up in chair for meals.", "Hearing aids in place.", "Glucose readings within target."]
CONTEXT = ["Discussed at bullet rounds.", "Spoke with {f} by phone re plan.", "Pt aware of plan.", "Will continue to follow.",
           "EDD reviewed with team.", "Plan reviewed with MRP and charge nurse.", "Updated HCCSS care coordinator.",
           "Barrier escalated to manager.", "Next review at rounds {d}.", "Chart reviewed.", "Pt seen at bedside.",
           "Goals of care discussed, remains full code.", "Pt states wants to go home eventually.",
           "{F} visiting daily.", "Medication reconciliation done.", "Bed meeting this am, pt on ALC list.",
           "Pt participates in care, motivated.", "Social history: widowed, lives in bungalow.",
           "Previously independent with ADLs, now needs assist.", "Referred to geriatric assessment."]
MDLINES = ["Hx reviewed, overnight events noted.", "Exam: chest clear, HS normal, abdo soft.", "Cr stable at baseline.",
           "Hgb stable.", "Continue current meds.", "BP controlled.", "INR therapeutic.", "Mobilize as tolerated.",
           "A/P: stable, plan as below.", "Electrolytes replaced.", "No new issues today."]
ROLES = {"PFC": "Patient flow coordinator note", "SW": "Social work note", "RN": "Nursing note",
         "MD": "Physician progress note", "OT": "Occupational therapy note", "PT": "Physiotherapy note"}
ROLE_W = {"PFC": 0.3, "SW": 0.25, "RN": 0.25, "MD": 0.12, "OT": 0.04, "PT": 0.04}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "tomorrow", "next week"]
ABBREV = [("patient", "pt"), ("discharge", "d/c"), ("with", "w/"), ("family", "fam"), ("follow up", "f/u")]


def fill(s, rng):
    f = rng.choice(FAMILY)
    return s.format(h=rng.choice(LTC_HOMES), f=f, F=f.capitalize(), r=rng.choice(REHAB_SITES), d=rng.choice(DAYS))


def noisy(s, rng):
    for long, short in ABBREV:
        if rng.random() < 0.5:
            s = s.replace(long, short)
    if rng.random() < 0.15:  # one dropped or doubled letter
        i = rng.randrange(1, max(2, len(s) - 1))
        s = s[:i] + s[i + 1:] if rng.random() < 0.5 else s[:i] + s[i] + s[i:]
    return s


def write_note(rng, role, active, resolved, primary):
    """Return (text, sentences, evidence index): filler, barrier sentences, resolved distractors."""
    n_fill = {"RN": (6, 12), "MD": (2, 5), "OT": (4, 8), "PT": (4, 8)}.get(role, (2, 5))
    sents = [noisy(x, rng) for x in rng.sample(FILLER, rng.randint(*n_fill))]
    if role == "MD":
        sents += [noisy(x, rng) for x in rng.sample(MDLINES, rng.randint(4, 8))]
    if role in ("PFC", "SW", "MD") or rng.random() < 0.3:
        sents += [noisy(fill(x, rng), rng) for x in rng.sample(CONTEXT, rng.randint(2, 6))]
    if rng.random() < 0.1:   # some long notes
        sents += [noisy(fill(x, rng), rng) for x in rng.sample(FILLER + CONTEXT, rng.randint(6, 12))]
    rng.shuffle(sents)
    evidence_texts = []
    for code in active:
        k = 2 if (code == primary and role in ("PFC", "SW") and rng.random() < 0.5) else 1
        for s in rng.sample(T[code], min(k, len(T[code]))):
            evidence_texts.append(noisy(fill(s, rng), rng))
    for code in resolved:
        if code in RESOLVED and rng.random() < 0.7:
            sents.append(noisy(fill(rng.choice(RESOLVED[code]), rng), rng))
    for e in evidence_texts:
        sents.insert(rng.randrange(len(sents) + 1), e)
    if primary == "NONE" and rng.random() < 0.3:
        sents.append("D/c planning: anticipate home when medically ready.")
    ev = [i for i, s in enumerate(sents) if s in evidence_texts[:1]] if evidence_texts else []
    return " ".join(sents), sents, (ev[0] if ev else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "work", "data"))
    ap.add_argument("--encounters", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=20261203)
    a = ap.parse_args()
    rng, nrng = random.Random(a.seed), np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    year0 = dt.date(2026, 1, 1)

    site_w = np.array([s[2] for s in SITES], float); site_w /= site_w.sum()
    patients, encounters, episodes, notes, labels = [], [], [], [], []
    n_pat = int(a.encounters * 0.75)
    for p in range(n_pat):
        age = int(np.clip(nrng.normal(74, 13), 19, 102))
        patients.append({"patient_id": f"P{p:05d}", "age": age, "sex": rng.choice("FM"),
                         "region": rng.choice(["City", "West end", "County south", "North rural", "East rural", "Lakeshore"]),
                         "lives_alone": int(rng.random() < 0.38), "caregiver": int(rng.random() < 0.55)})
    note_id = 0
    for e in range(a.encounters):
        pat = patients[rng.randrange(n_pat)]
        si = int(nrng.choice(len(SITES), p=site_w)); site = SITES[si]
        admit = year0 + dt.timedelta(days=int(nrng.integers(0, 365)))
        q = min(3, (admit - year0).days // 91)
        acute = max(1, int(nrng.lognormal(1.6, 0.6)))
        alc_p = 0.04 + 0.12 * (pat["age"] >= 75) + 0.05 * pat["lives_alone"]
        enc = {"encounter_id": f"E{e:06d}", "patient_id": pat["patient_id"], "site": site[0],
               "unit": rng.choice(["Medicine A", "Medicine B", "Medicine C"]) if site[0] == "A" else "Medicine",
               "admit_date": admit.isoformat(), "acute_days": acute, "alc": 0}
        if rng.random() >= alc_p:
            enc.update(discharge_date=(admit + dt.timedelta(days=acute)).isoformat(), los_days=acute,
                       disposition=rng.choice(["Home", "Home", "Home with HCCSS", "Retirement home", "Died", "Transfer"]))
            encounters.append(enc)
            continue
        w = {c: v * DRIFT.get((site[0], c), [1, 1, 1, 1])[q] for c, v in site[3].items()}
        primary = rng.choices(list(w), weights=list(w.values()))[0]
        secondary = [c for c in rng.sample(ALC_CODES, 2) if c != primary][: (1 if rng.random() < 0.4 else 0)]
        alc_days = max(1, int(nrng.gamma(2.0, ALC_DAYS_MEAN[primary] / 2.0)))
        alc_start = admit + dt.timedelta(days=acute)
        alc_end = alc_start + dt.timedelta(days=alc_days)
        sec_end = {c: alc_start + dt.timedelta(days=rng.randint(1, max(1, alc_days // 2))) for c in secondary}
        dest = {"LTC": "LTC", "HOMECARE": "Home with HCCSS", "REHAB": "Rehab/CCC", "HOUSING": "Retirement home"}.get(primary, "Home")
        enc.update(alc=1, discharge_date=alc_end.isoformat(), los_days=acute + alc_days, disposition=dest)
        encounters.append(enc)
        episodes.append({"episode_id": f"A{len(episodes):05d}", "encounter_id": enc["encounter_id"], "site": site[0],
                         "alc_start": alc_start.isoformat(), "alc_end": alc_end.isoformat(), "alc_days": alc_days,
                         "primary_barrier": primary, "secondary_barriers": ";".join(secondary), "destination": dest})
        medical_flare = rng.random() < 0.12
        n_notes = int(np.clip(nrng.poisson(2 + alc_days / 5), 3, 15))
        days = sorted(rng.sample(range(-min(acute, 3), alc_days), min(n_notes, alc_days + min(acute, 3))))
        flare_day = rng.randrange(0, max(1, alc_days)) if medical_flare else None
        for d in days:
            date = alc_start + dt.timedelta(days=d)
            role = rng.choices(list(ROLE_W), weights=list(ROLE_W.values()))[0]
            if d < 0:
                active, resolved, prim = [], [], "NONE"
            elif flare_day is not None and flare_day <= d < flare_day + 3:
                active, resolved, prim = ["MEDICAL"], [], "MEDICAL"
            else:
                active = [primary] + [c for c in secondary if date < sec_end[c]]
                resolved = [c for c in secondary if date >= sec_end[c]] + (["MEDICAL"] if flare_day is not None and d >= flare_day + 3 else [])
                prim = primary
                if role in ("RN", "MD", "OT", "PT") and rng.random() < 0.35:
                    active, prim = [], "NONE"      # clinical notes often say nothing about the barrier
            text, sents, ev = write_note(rng, role, active, resolved, prim)
            nid = f"N{note_id:06d}"; note_id += 1
            notes.append({"note_id": nid, "encounter_id": enc["encounter_id"], "episode_id": episodes[-1]["episode_id"],
                          "site": site[0], "note_date": date.isoformat(), "author_role": role,
                          "text": f"{ROLES[role]}. {text}"})
            labels.append({"note_id": nid, "primary": prim, "active": active, "resolved": resolved,
                           "evidence_sentence": ev})

    # Split by episode so no episode spans train and test: 80 / 10 / 10
    eps = [x["episode_id"] for x in episodes]; rng.shuffle(eps)
    cut1, cut2 = int(len(eps) * 0.8), int(len(eps) * 0.9)
    split = {**{x: "train" for x in eps[:cut1]}, **{x: "dev" for x in eps[cut1:cut2]}, **{x: "test" for x in eps[cut2:]}}
    for n in notes:
        n["split"] = split[n["episode_id"]]

    def wcsv(name, rows):
        with open(os.path.join(a.out, name), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader(); wr.writerows(rows)
    wcsv("sites.csv", [{"site": s[0], "name": s[1], "medicine_beds": s[2]} for s in SITES])
    wcsv("patients.csv", patients)
    wcsv("encounters.csv", [{k: x.get(k, "") for k in ["encounter_id", "patient_id", "site", "unit", "admit_date",
                             "discharge_date", "los_days", "acute_days", "alc", "disposition"]} for x in encounters])
    wcsv("alc_episodes.csv", episodes)
    with open(os.path.join(a.out, "notes.jsonl"), "w") as fh:
        for n in notes: fh.write(json.dumps(n) + "\n")
    with open(os.path.join(a.out, "note_labels.hidden.jsonl"), "w") as fh:
        for l in labels: fh.write(json.dumps(l) + "\n")

    from collections import Counter
    print(f"patients {len(patients)}, encounters {len(encounters)}, ALC episodes {len(episodes)} "
          f"({len(episodes) / len(encounters):.1%}), notes {len(notes)}")
    print("note labels:", dict(Counter(l["primary"] for l in labels).most_common()))
    print("splits:", dict(Counter(n["split"] for n in notes)))
    print("mean words per note:", round(np.mean([len(n["text"].split()) for n in notes]), 1))


if __name__ == "__main__":
    main()
