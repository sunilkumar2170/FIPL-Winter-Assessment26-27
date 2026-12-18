"""Loads the knowledge base (past tickets + module notes) into flat search documents.

Every document keeps two kinds of text apart from the start:
  public_*  - safe for any viewer
  tech_*    - developer-only fix, never copied into public fields
Doing the split here, once, means the rest of the code never has to guess.
"""
import json
import re

from solution import config
from solution.text import error_codes, sentences, tokenize

DEV_MARKER = "assigned developer only:"

# a sentence after the developer part is public again only if it starts with
# a non-developer actor. Anything else stays private - safer default.
PUBLIC_ACTORS = ("support", "finance", "stores", "sales", "hr", "payroll", "the buyer",
                 "buyer", "ask stores", "ask the", "functional", "the client", "client")

# things that only ever show up in developer fixes.
# The table-name part must stay case-sensitive and must not follow a hyphen:
# with re.I it also caught "ticket_id" and the note id "MOD-HR_PAYROLL", which
# wiped the summary of every answer built from the HR/payroll notes.
TECH_TOKEN_RE = re.compile(
    r"(?-i:(?<![\w-])[A-Z]{2,}_[A-Z_]{2,}\b)"    # VAL_LOCK, SO_SAVE_REQUEST
    r"|\bHF-[\d.]+-\d+\b"                          # hotfixes
    r"|\b[a-z]+(?:-[a-z]+)*-(?:worker|handler|renderer|spooler|refresher|cache)\b"
    r"|\b(?:database|sql|hotfix|patch|server|trust store|restart(?:ed|s)?|stack ?trace)\b",
    re.I,
)

OUT_OF_SCOPE_HINTS = ("project team", "account manager", "outside erp", "client's it team",
                      "no erp document", "not a support", "for scope", "for a quote")

ERROR_PREFIX_MODULE = {"FIN": "finance", "INV": "inventory", "SAL": "sales",
                       "PRC": "procurement", "HR": "hr_payroll"}

# Hand-picked words per module. The notes give us most of the vocabulary,
# these are the words clients actually type.
MODULE_SEEDS = {
    "finance": "cashbook bank ledger journal trial balance account accounting monthend period "
               "statement petty voucher expense claim cash reconcile matching payment voided "
               "controller tax year-end opening",
    "inventory": "stock store shelf batch serial count valuation label transfer reservation useby "
                 "expired pick picking crate tool loan goods issue bin quantity quality hold",
    "sales": "customer delivery pricelist price discount credit coupon einv quote salesperson "
             "ordernumber sales return dispatch customer-copy",
    "procurement": "supplier buyer purchase po buying requisition catalogue approval approver "
                   "quote-request vendor receipt",
    "hr_payroll": "employee payslip pay payroll leave attendance clock joiner hr department contract "
                  "badge emergency salary absent payrun bankfile shift",
}


def module_from_codes(codes):
    votes = {}
    for code in codes:
        mod = ERROR_PREFIX_MODULE.get(code.split("-")[0])
        if mod:
            votes[mod] = votes.get(mod, 0) + 1
    if not votes:
        return None
    return max(sorted(votes), key=votes.get)


def split_solution(solution):
    """Return (public_sentences, tech_sentences) for a past ticket solution."""
    public, tech = [], []
    in_dev = False
    for s in sentences(solution):
        low = s.lower()
        if low.startswith(DEV_MARKER):
            in_dev = True
            tech.append(s[len(DEV_MARKER):].strip())
            continue
        if in_dev and not low.startswith(PUBLIC_ACTORS):
            tech.append(s)
            continue
        in_dev = False
        public.append(s)
    return public, tech


def is_technical(text, extra_tokens=()):
    if TECH_TOKEN_RE.search(text):
        return True
    low = text.lower()
    return any(t in low for t in extra_tokens)


def strip_after_asking(s):
    # "after asking, the bill was..." -> "The bill was..."
    s = re.sub(r"^after asking,\s*", "", s, flags=re.I)
    return s[:1].upper() + s[1:] if s else s


def load_past_tickets(path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    docs = []
    for t in raw:
        public, tech = split_solution(t.get("solution", ""))
        is_dev = t.get("resolved_by_role") == "developer" or bool(tech)
        steps = list(t.get("resolution_steps") or [])
        if is_dev:
            # we can't tell for sure which listed steps are developer actions, so
            # for dev tickets all listed steps go to the private side
            public_steps = []
            tech_steps = steps
        else:
            public_steps = steps
            tech_steps = []

        sol_low = (t.get("solution") or "").lower()
        out_of_scope = any(h in sol_low for h in OUT_OF_SCOPE_HINTS)

        problem = " ".join(x for x in [t.get("subject"), t.get("description"),
                                       t.get("attachments_text")] if x)
        codes = sorted(set(t.get("error_codes") or []) | set(error_codes(problem)))
        public_text = " ".join(strip_after_asking(s) for s in public)

        docs.append({
            "key": t["ticket_id"],
            "id": t["ticket_id"],
            "source_type": "ticket",
            "title": t.get("subject", ""),
            "problem": problem,
            "public_text": public_text,
            "public_steps": public_steps,
            "root_cause": t.get("root_cause", ""),
            "tech_text": " ".join(tech),
            "tech_steps": tech_steps,
            "role": t.get("resolved_by_role", "support"),
            "requires_dev": is_dev,
            "out_of_scope": out_of_scope,
            "error_codes": codes,
            "config_keys": t.get("config_keys") or [],
            "portal_module": t.get("module"),
            # problem text counts twice - a new ticket looks like the old problem,
            # not like the old answer
            "search_text": f"{problem} {problem} {t.get('root_cause', '')} {public_text}",
        })
    return docs


def load_module_notes(modules_dir=config.MODULES_DIR):
    """Cut each note into small chunks: one per 'Common calls' bullet, one per paragraph."""
    docs = []
    for mod in config.MODULES:
        path = modules_dir / f"{mod}.txt"
        if not path.exists():
            continue
        note_id = f"MOD-{mod.upper()}"
        text = path.read_text(encoding="utf-8")
        n = 0
        for block in re.split(r"\n\s*\n", text):
            lines = [l.strip() for l in block.strip().splitlines() if l.strip()]
            bullets = [l[1:].strip() for l in lines if l.startswith("-")]
            prose = [l for l in lines if not l.startswith("-")]
            if prose and len(" ".join(prose).split()) > 6:
                n += 1
                body = " ".join(prose)
                docs.append(_note_doc(note_id, mod, n, body, body, []))
            for b in bullets:
                n += 1
                problem, _, fix = b.partition(":")
                steps = []
                for part in re.split(r";|, then ", fix):
                    part = part.strip().rstrip(".")
                    if not part:
                        continue
                    # "...review them; they do not count as paid money" is a note, not a step
                    if steps and part.lower().startswith(("they ", "it ", "this ", "that ")):
                        steps[-1] += f" ({part})"
                    else:
                        steps.append(part[:1].upper() + part[1:])
                docs.append(_note_doc(note_id, mod, n, problem.strip(), fix.strip(), steps))
    return docs


def _note_doc(note_id, module, n, problem, fix, steps):
    return {
        "key": f"{note_id}#{n}",
        "id": note_id,
        "source_type": "module_note",
        "title": problem[:80],
        "problem": problem,
        "public_text": fix[:1].upper() + fix[1:] if fix else "",
        "public_steps": steps,
        "root_cause": "",
        "tech_text": "",
        "tech_steps": [],
        "role": "support",
        "requires_dev": False,
        "out_of_scope": False,
        "error_codes": [],
        "config_keys": [],
        "module": module,
        "is_faq": bool(steps),
        "search_text": f"{problem} {problem} {fix}",
    }


def module_scores(text, seed_tokens):
    toks = tokenize(text)
    scores = {m: 0.0 for m in config.MODULES}
    for tok in toks:
        for m, seeds in seed_tokens.items():
            if tok in seeds:
                scores[m] += 1.0
    return scores


def seed_tokens():
    return {m: set(tokenize(words)) for m, words in MODULE_SEEDS.items()}


def build_documents(tickets_path):
    seeds = seed_tokens()
    tickets = load_past_tickets(tickets_path)
    for d in tickets:
        mod = module_from_codes(d["error_codes"])
        if not mod:
            sc = module_scores(d["search_text"], seeds)
            best = max(config.MODULES, key=lambda m: sc[m])
            mod = best if sc[best] > 0 else "other"
        d["module"] = mod
    notes = load_module_notes()
    return tickets + notes


def collect_tech_tokens(docs):
    """Words that appear in developer fixes. Used later as a leak check on public text."""
    found = set()
    for d in docs:
        blob = d["tech_text"] + " " + " ".join(d["tech_steps"])
        for m in TECH_TOKEN_RE.finditer(blob):
            found.add(m.group(0).lower())
    return sorted(found)
