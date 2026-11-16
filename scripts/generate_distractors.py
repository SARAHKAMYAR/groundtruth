"""Generate the firm's "long tail": deterministic distractor documents.

A real document management system is mostly boilerplate: scheduling orders,
notices, intake notes, billing narratives, cover letters. They mention the same
statutes, parties and topics as the authoritative opinions and memos, but they
never contain the answer to a research question. That makes them the hard
negatives a retriever has to learn to rank below the real authority.

Run:  python scripts/generate_distractors.py --n 400 --seed 7
Output is fully deterministic for a given seed, so the dataset fingerprint is
stable and CI results are reproducible.
"""

from __future__ import annotations

import argparse
import random
from datetime import date, timedelta
from pathlib import Path

FIRST = ["Alma", "Bruno", "Celeste", "Dmitri", "Esther", "Farid", "Greta", "Hector", "Ines", "Jonah",
         "Keiko", "Leopold", "Mira", "Nolan", "Odette", "Pavel", "Quinn", "Rosalind", "Silas", "Talia",
         "Ulrich", "Vera", "Wendell", "Ximena", "Yusuf", "Zora"]
LAST = ["Abernethy", "Baptiste", "Carrow", "Dabrowski", "Ellingham", "Fenwick", "Galloway", "Hargrove",
        "Iwasaki", "Jessup", "Kurtz", "Lockhart", "Mendoza", "Northcott", "Oyelaran", "Pruitt", "Quintero",
        "Rasmussen", "Sabatini", "Thorne", "Underwood", "Valdez", "Winslow", "Yarrow", "Zelinski"]
CO_A = ["Ashgrove", "Bellmont", "Cedar Point", "Driftwood", "Elmhurst", "Foxhollow", "Granite Bay", "Highline",
        "Ironwood", "Juniper", "Kingsbridge", "Lakeport", "Meridian", "Northfield", "Oakhaven", "Pinecrest",
        "Quarrytown", "Riverbend", "Silverlake", "Timberline"]
CO_B = ["Logistics", "Dental Group", "Property Management", "Builders", "Foods", "Medical Partners",
        "Insurance Agency", "Supply Co.", "Analytics", "Auto Sales", "Hospitality", "Holdings", "Mechanical",
        "Pharmacy", "Credit Union", "Staffing", "Textiles", "Marine", "Wireless", "Realty"]
COURTS = ["Superior Court of Harlan County", "Superior Court of Lakeport County", "Wexford Court of Appeals",
          "United States District Court for the District of Wexford", "Superior Court of Tannery County"]
JUDGES = ["Whitfield", "Albrecht", "Nakashima", "Delgado", "Castellanos", "Ellery", "Paterson", "Reyes", "Emerson"]
ATTYS = ["T. Hale", "R. Okonkwo", "M. Ferreira", "L. Brandt", "S. Adeyemi", "K. Lindholm", "J. Marchetti"]

TOPICS = {
    "noncompete": ("restrictive covenant", ["Wex. Rev. Stat. § 22-410", "Pellham v. Arcturus Freight Lines"],
                   "a former employee who signed a noncompetition agreement and has joined a competitor"),
    "lease": ("commercial lease dispute", ["the force majeure clause", "Ravel Holdings v. Sutter Mills"],
              "unpaid rent under a commercial lease after the tenant closed its store"),
    "deposit": ("security deposit claim", ["Wex. Rev. Stat. § 47-212", "the Residential Tenancies Act"],
                "a tenant's demand for return of a security deposit"),
    "premises": ("premises liability", ["Wex. Rev. Stat. § 12-415", "comparative fault"],
                 "a customer who fell inside the client's store"),
    "construction": ("construction defect", ["Wex. Rev. Stat. § 12-305", "Wex. Rev. Stat. § 12-207"],
                     "water intrusion and cladding defects at a residential building"),
    "insurance": ("insurance coverage", ["the duty to defend", "the pollution exclusion"],
                  "the carrier's reservation of rights on a general liability claim"),
    "pleading": ("motion to dismiss", ["Wex. R. Civ. P. 12(b)(6)", "Wex. R. Civ. P. 9(b)"],
                 "a complaint alleging fraud and civil conspiracy"),
    "discovery": ("discovery dispute", ["Fed. R. Civ. P. 37(e)", "Wex. R. Civ. P. 26(b)(3)"],
                  "the scope of electronically stored information and privilege logs"),
    "trade_secret": ("trade secret misappropriation", ["Wex. Rev. Stat. § 31-102", "the customer database"],
                     "a departing salesperson who may have copied customer files"),
    "arbitration": ("arbitration clause", ["the class action waiver", "unconscionability"],
                    "a motion to compel individual arbitration of consumer claims"),
    "whistleblower": ("retaliation claim", ["Wex. Rev. Stat. § 22-118", "the progressive discipline policy"],
                      "an employee terminated shortly after a safety complaint"),
    "malpractice": ("medical negligence", ["Wex. Rev. Stat. § 33-107", "the affidavit of merit"],
                    "a surgical complication alleged to have caused permanent injury"),
    "government": ("claim against public entity", ["Wex. Rev. Stat. § 9-204", "the notice of claim"],
                   "a roadway injury involving a state-maintained highway"),
    "defamation": ("defamation", ["Wex. Rev. Stat. § 22-305", "qualified privilege"],
                   "statements made by a former employer during a reference check"),
    "consumer": ("consumer protection", ["Wex. Rev. Stat. § 51-302", "ascertainable loss"],
                 "a vehicle sale in which the dealer's disclosures are disputed"),
    "veil": ("veil piercing", ["alter ego liability", "member draws"],
             "an unpaid supplier seeking to reach the owner of a dissolved LLC"),
    "fees": ("attorney fee dispute", ["Wex. Rev. Stat. § 12-905", "the prevailing party"],
             "a one-sided fee provision in an equipment lease"),
}


class G:
    def __init__(self, seed: int):
        self.r = random.Random(seed)

    def pick(self, xs):
        return self.r.choice(xs)

    def person(self):
        return f"{self.pick(FIRST)} {self.pick(LAST)}"

    def company(self):
        return f"{self.pick(CO_A)} {self.pick(CO_B)}"

    def day(self, start=2004, end=2025):
        d0 = date(start, 1, 1)
        return d0 + timedelta(days=self.r.randrange((date(end, 12, 31) - d0).days))

    def docket(self, d: date):
        return f"No. {d.year}-CV-{self.r.randrange(100, 9999):04d}"

    def matter(self, d: date):
        return f"Matter {d.year % 100:02d}-{self.r.randrange(1, 9999):04d}"


def scheduling_order(g: G, topic: str):
    d = g.day(); court = g.pick(COURTS); dk = g.docket(d)
    p, dfn = g.person(), g.company()
    label, cites, _ = TOPICS[topic]
    body = f"""{court.upper()}
{p}, Plaintiff, v. {dfn}, Defendant.
{dk}

SCHEDULING ORDER

Pursuant to the case management conference held on {d:%B %d, %Y}, the Court enters the following schedule in this {label} action. Fact discovery shall be completed by {d + timedelta(days=g.r.randrange(150, 270)):%B %d, %Y}. Plaintiff shall disclose expert witnesses within thirty days after the close of fact discovery, and Defendant shall disclose experts thirty days thereafter. Dispositive motions shall be filed no later than {d + timedelta(days=g.r.randrange(300, 420)):%B %d, %Y}.

The parties have advised the Court that the dispute concerns {cites[0]} and related issues. Nothing in this Order expresses any view on the merits. Any party seeking to modify these deadlines must file a motion showing good cause before the deadline expires. The parties shall meet and confer in good faith before filing any discovery motion and shall certify that they have done so.

A final pretrial conference is set for {d + timedelta(days=g.r.randrange(450, 540)):%B %d, %Y} at 9:00 a.m. Trial counsel must attend in person.

SO ORDERED.
Judge {g.pick(JUDGES)}
"""
    return dict(title=f"Scheduling Order — {p} v. {dfn}", doc_type="order", court=court, date=d, docket=dk), body


def notice_of_appearance(g: G, topic: str):
    d = g.day(); court = g.pick(COURTS); dk = g.docket(d)
    p, dfn, atty = g.company(), g.person(), g.pick(ATTYS)
    body = f"""{court.upper()}
{p}, Plaintiff, v. {dfn}, Defendant.
{dk}

NOTICE OF APPEARANCE

PLEASE TAKE NOTICE that {atty} of Hale & Merrow LLP hereby appears as counsel of record for {p} in the above-captioned matter. All pleadings, notices, orders, and correspondence should be served on the undersigned at the address below. This appearance is in addition to, and not in substitution for, any counsel previously appearing.

Dated: {d:%B %d, %Y}

Respectfully submitted,
{atty}
Hale & Merrow LLP
400 Harbor Street, Suite 1200
Lakeport, Wexford

CERTIFICATE OF SERVICE. I certify that on {d:%B %d, %Y}, I served a copy of this Notice on all counsel of record through the court's electronic filing system.
"""
    return dict(title=f"Notice of Appearance — {p} v. {dfn}", doc_type="notice", court=court, date=d, docket=dk), body


def stipulation(g: G, topic: str):
    d = g.day(); court = g.pick(COURTS); dk = g.docket(d)
    p, dfn = g.person(), g.company()
    days = g.pick([14, 21, 30, 45])
    label, cites, _ = TOPICS[topic]
    body = f"""{court.upper()}
{p}, Plaintiff, v. {dfn}, Defendant.
{dk}

STIPULATION AND [PROPOSED] ORDER EXTENDING TIME

The parties, through counsel, stipulate as follows. Defendant's deadline to answer, move, or otherwise respond to the complaint is extended by {days} days. The parties are engaged in informal discussions regarding {cites[1]} and believe that additional time will allow them to narrow the issues in this {label} matter. This is the {g.pick(['first', 'second'])} request for an extension of this deadline, and the extension will not affect any other date set by the Court.

Nothing in this stipulation waives any defense, including any defense of lack of personal jurisdiction, improper venue, or failure to state a claim, all of which are expressly preserved.

Dated: {d:%B %d, %Y}

IT IS SO ORDERED.
"""
    return dict(title=f"Stipulation Extending Time — {p} v. {dfn}", doc_type="stipulation", court=court, date=d, docket=dk), body


def intake(g: G, topic: str):
    d = g.day(); client = g.company(); mt = g.matter(d); atty = g.pick(ATTYS)
    label, cites, story = TOPICS[topic]
    extra = g.pick([
        "The client has not yet located all of the relevant documents and will send them next week.",
        "Opposing counsel has not been identified. The client prefers a quick business resolution.",
        "The client asked about likely costs through trial and was given a preliminary range.",
        "Conflicts check cleared on the intake date. Engagement letter sent for signature.",
    ])
    body = f"""HALE & MERROW LLP — NEW MATTER INTAKE — CONFIDENTIAL

Client: {client}
{mt}
Responsible attorney: {atty}
Intake date: {d:%B %d, %Y}
Practice area: {label}

Summary of facts as reported by client. The client contacted the firm regarding {story}. The client's representative, {g.person()}, provided a short chronology by telephone and promised to forward the relevant agreements and correspondence. The client wants an initial assessment of its options, including whether {cites[0]} applies and how {cites[1]} may affect the analysis.

Preliminary issues to research. Applicable limitations period; whether any contractual notice provisions have been triggered; potential counterclaims; insurance coverage for defense costs; document preservation obligations.

Next steps. Send litigation hold letter to client. Calendar limitations date after confirming accrual. Prepare a short research memo for the responsible attorney within two weeks. {extra}

No research has been performed as of the date of this intake, and nothing in this summary should be relied upon as legal analysis.
"""
    return dict(title=f"Matter Intake — {client} ({label})", doc_type="intake", court="internal", date=d, docket=mt), body


def billing(g: G, topic: str):
    d = g.day(); client = g.company(); mt = g.matter(d)
    label, cites, _ = TOPICS[topic]
    lines = []
    for i in range(g.r.randrange(5, 9)):
        dd = d + timedelta(days=i * g.r.randrange(1, 4))
        hrs = g.pick([0.2, 0.3, 0.5, 0.8, 1.0, 1.4, 2.0, 2.6, 3.1])
        task = g.pick([
            f"Research regarding {cites[0]}; draft notes for file",
            f"Review client documents relating to {label}",
            f"Telephone conference with client regarding {cites[1]}",
            "Draft correspondence to opposing counsel regarding scheduling",
            f"Revise draft memorandum on {label} issues",
            "Review and revise discovery responses",
            "Prepare for and attend status conference",
            f"Analyze case law cited in opposing brief regarding {cites[0]}",
        ])
        lines.append(f"{dd:%m/%d/%Y}  {g.pick(ATTYS):<12}  {hrs:>4.1f}  {task}.")
    body = f"""HALE & MERROW LLP — PRE-BILL WORKSHEET

Client: {client}
{mt}
Billing period ending: {d + timedelta(days=30):%B %d, %Y}
Practice area: {label}

Date        Timekeeper    Hours  Narrative
""" + "\n".join(lines) + """

Billing partner notes: Write down any entries over two hours that lack a specific description. Confirm that research entries are not duplicative before the invoice is released.
"""
    return dict(title=f"Pre-Bill — {client}", doc_type="billing", court="internal", date=d, docket=mt), body


def cover_letter(g: G, topic: str):
    d = g.day(); client = g.company(); mt = g.matter(d); atty = g.pick(ATTYS)
    label, cites, _ = TOPICS[topic]
    body = f"""HALE & MERROW LLP
400 Harbor Street, Suite 1200, Lakeport, Wexford

{d:%B %d, %Y}

{g.person()}
General Counsel, {client}

Re: {mt} — {label}

Dear Counsel:

Enclosed please find the documents produced by the opposing party in the above matter, together with an index prepared by our litigation support staff. We have not yet completed our review. Our preliminary observation is that the production is incomplete with respect to communications concerning {cites[1]}, and we expect to raise that issue at the next meet-and-confer.

Please let us know if you would like to schedule a call to discuss {cites[0]} and the next phase of the case. As always, please do not forward this letter outside your legal department, so that privilege is preserved.

Very truly yours,
{atty}
Hale & Merrow LLP
"""
    return dict(title=f"Cover Letter — {mt}", doc_type="correspondence", court="internal", date=d, docket=mt), body


def deposition_notice(g: G, topic: str):
    d = g.day(); court = g.pick(COURTS); dk = g.docket(d)
    p, dfn, w = g.company(), g.company(), g.person()
    body = f"""{court.upper()}
{p}, Plaintiff, v. {dfn}, Defendant.
{dk}

NOTICE OF DEPOSITION

PLEASE TAKE NOTICE that Plaintiff will take the deposition upon oral examination of {w} on {d + timedelta(days=21):%B %d, %Y}, beginning at 9:30 a.m., at the offices of Hale & Merrow LLP, 400 Harbor Street, Suite 1200, Lakeport, Wexford. The deposition will be recorded stenographically and by video and will continue from day to day until completed.

The deponent is requested to bring the documents listed in the attached Schedule A, including all communications relating to {TOPICS[topic][1][1]}. The deposition is being taken for purposes of discovery, for use at trial, and for any other purpose permitted under the applicable rules.

Dated: {d:%B %d, %Y}
"""
    return dict(title=f"Notice of Deposition — {w}", doc_type="notice", court=court, date=d, docket=dk), body


def status_report(g: G, topic: str):
    d = g.day(); client = g.company(); mt = g.matter(d); atty = g.pick(ATTYS)
    label, cites, story = TOPICS[topic]
    status = g.pick(["discovery is ongoing", "the parties are exchanging settlement proposals",
                     "a motion is fully briefed and awaiting decision", "mediation is scheduled next quarter"])
    body = f"""HALE & MERROW LLP — QUARTERLY CASE STATUS REPORT

To: {client}
From: {atty}
{mt}
Date: {d:%B %d, %Y}

Status. This matter concerns {story}. At present, {status}. We do not anticipate significant activity in the next thirty days.

Budget. Fees incurred this quarter were within the approved budget. We will provide an updated estimate if the court's ruling on {cites[0]} changes the scope of discovery.

Key dates. We will confirm upcoming deadlines once the court issues its next order. Please contact us if there are business developments that may affect the case, including personnel changes or new communications with the opposing party.

This report is a status update only and does not contain a legal analysis of {cites[1]}.
"""
    return dict(title=f"Status Report — {client}", doc_type="status_report", court="internal", date=d, docket=mt), body


FAMILIES = [scheduling_order, notice_of_appearance, stipulation, intake, billing, cover_letter,
            deposition_notice, status_report]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("data/corpus/generated"))
    args = ap.parse_args()

    g = G(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.md"):
        old.unlink()
    topics = sorted(TOPICS)
    for i in range(args.n):
        fam = FAMILIES[i % len(FAMILIES)]
        topic = g.pick(topics)
        meta, body = fam(g, topic)
        doc_id = f"gen-{i:04d}-{fam.__name__.replace('_', '-')}"
        fm = "\n".join([
            "---",
            f"doc_id: {doc_id}",
            f"title: \"{meta['title']}\"",
            f"doc_type: {meta['doc_type']}",
            f"court: \"{meta['court']}\"",
            f"date: {meta['date']:%Y-%m-%d}",
            f"docket: \"{meta['docket']}\"",
            f"practice_area: {topic}",
            "synthetic: true",
            "---",
            "",
        ])
        (args.out / f"{doc_id}.md").write_text(fm + body, encoding="utf-8")
    print(f"wrote {args.n} distractor documents to {args.out}")


if __name__ == "__main__":
    main()
