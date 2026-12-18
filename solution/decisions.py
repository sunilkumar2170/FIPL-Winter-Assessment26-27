"""Rule based checks: scope (R1), clarity (R2), module (R6), injection.

These are plain rules on purpose. They are cheap, fast, give the same answer
every run, and when one is wrong I can see exactly which rule fired.
"""
import re

from solution import config
from solution.kb import module_from_codes, module_scores, seed_tokens
from solution.text import tokenize

_SEEDS = seed_tokens()

# --- R1: is this a support problem at all? --------------------------------

OUT_OF_SCOPE_RULES = [
    ("new_feature", r"\b(build|create|develop|design|add)\b[^.]{0,40}\bnew\b"
                    r"|\bnew (feature|screen|report|dashboard|module|field|workflow)\b"
                    r"|\bfeature request\b|\bcustomi[sz](e|ation)\b"),
    ("training", r"\b(training|train (our|the|my|new)|workshop|course|tutorial|demo session)\b"),
    ("commercial", r"\b(licen[cs]e|renewal|subscription)\b[^.]{0,60}\b(cost|price|quote)\b"
                   r"|\b(quote|quotation|price|cost)\b[^.]{0,40}\b(licen[cs]e|users|workshop|training|course)\b"),
    ("project", r"\b(migrat\w*|data move|bring\b[^.]{0,40}\bold system|integrat\w*"
                r"|connect (our )?(web ?shop|website|online store|shop))\b"),
    ("it_hardware", r"\b(scanner|keyboard|mouse|laptop|wi-?fi|vpn|internet connection|router)\b"),
]

# these kinds of requests are not about a module's screens, so they go to "other"
NO_MODULE_KINDS = {"training", "commercial", "it_hardware"}


def check_scope(text, hits):
    """Returns (solvable, confidence, reason, kind)."""
    low = text.lower()
    fired = [name for name, pat in OUT_OF_SCOPE_RULES if re.search(pat, low)]

    top = hits[0] if hits else None
    near_oos = bool(top and top["doc"]["out_of_scope"] and top["score"] >= 0.28)
    near_support = bool(top and not top["doc"]["out_of_scope"] and top["score"] >= config.STRONG_MATCH_SCORE)

    if fired and not near_support:
        conf = 0.9 if near_oos else 0.8
        return False, conf, f"Looks like a {fired[0].replace('_', ' ')} request, not a fault in the system.", fired[0]
    if near_oos and top["score"] >= 0.4:
        return False, 0.65, f"Closest past ticket {top['id']} was also a non-support request.", "similar_request"
    if fired and near_support:
        return True, 0.6, f"Has request wording but closely matches support ticket {top['id']}.", None
    if top and top["score"] >= config.STRONG_MATCH_SCORE:
        return True, 0.9, f"Matches a known support problem ({top['id']}).", None
    return True, 0.7, "Describes a problem with the ERP system rather than a request for new work.", None


# --- R2: is the ticket clear enough? ---------------------------------------

# client says outright that something is missing
MISSING_PATTERNS = [
    r"\b(?:i|we)?\s*(?:don'?t|do not|didn'?t|did not)\s+(?:have|know|remember)\s+([^.;?!]+)",
    r"\bno (sample|example|screenshot|file|log|details?|copy)\b(?: [a-z]+){0,3}",
    r"\bnot sure (?:which|what|about|if)\s+([^.;?!]+)",
    r"\bstill deciding\s+([^.;?!]+)",
    r"\bno idea\s+([^.;?!]*)",
]


def is_missing_info_sentence(sentence):
    """True when a sentence only says what the client doesn't have or know.

    "I don't know which customer list is in use" tells us what is missing, it
    doesn't describe the fault, so searching it just finds noise.
    """
    low = sentence.lower()
    stripped = low
    for pat in MISSING_PATTERNS:
        stripped = re.sub(pat, " ", stripped)
    if stripped == low:
        return False
    return len(tokenize(stripped)) < 3


VAGUE_PHRASES = ("not working", "pls check", "please check", "help pls", "pls help", "pls sort",
                 "something wrong", "is wrong", "not right", "issue pls", "check today")

GENERIC_MISSING = {
    "error": "exact error message or code (a screenshot helps)",
    "document": "document number involved (order, bill, receipt, employee or batch)",
    "steps": "steps that lead to the problem and when it started",
    "expected": "what you expected to happen instead",
}


def _clean_phrase(p):
    p = re.sub(r"\s+", " ", p).strip(" ,.-")
    p = re.sub(r"^(?:the|any|an|a)\s+", "", p)
    p = re.sub(r"\b(yet|here|with me|right now|now)\b", "", p).strip(" ,.")
    return p


def check_clarity(subject, description, codes, best_hit):
    text = f"{subject}. {description}"
    low = text.lower()

    explicit = []
    for pat in MISSING_PATTERNS:
        for m in re.finditer(pat, low):
            phrase = _clean_phrase(m.group(1) if m.groups() else m.group(0))
            if phrase and len(phrase) > 2:
                explicit.append(phrase)

    # count real words, leaving out error codes
    content = [t for t in tokenize(description) if not re.match(r"^[a-z]{2,5}(-[a-z]+)?-\d+$", t)]
    vague = len(content) < 4 or (len(content) < 7 and any(v in low for v in VAGUE_PHRASES))

    missing = list(dict.fromkeys(explicit))
    if vague:
        if not codes:
            missing.append(GENERIC_MISSING["error"])
        missing.append(GENERIC_MISSING["document"])
        missing.append(GENERIC_MISSING["steps"])
        # past tickets often start their steps with "Ask for ..." - reuse that
        if best_hit:
            for step in best_hit["doc"].get("public_steps", [])[:1]:
                if step.lower().startswith("ask for"):
                    missing.append(step[8:].strip().rstrip("."))
    is_clear = not explicit and not vague
    return is_clear, list(dict.fromkeys(missing)), vague


def suggest_rewrite(subject, description, module, missing, codes, is_fault=True):
    parts = [f"Subject: {subject.strip() or 'Short title of the problem'}"]
    if module and module != "other":
        parts.append(f"Module: {module}")
    if is_fault:
        parts.append(f"What happened: {description.strip()}")
        if not codes:
            parts.append("Error shown: <exact message or code>")
    else:
        parts.append(f"Request: {description.strip()}")
    for m in missing[:4]:
        if m.startswith(("exact error", "document number", "steps that")) and not is_fault:
            continue
        parts.append(f"{m[:1].upper() + m[1:]}: <please add>")
    parts.append("Expected result: <what should have happened>" if is_fault
                 else "Needed by: <date>")
    return "\n".join(parts)


# --- R6: module -------------------------------------------------------------

def classify_module(text, codes, portal_module, hits, scope_kind):
    if scope_kind in NO_MODULE_KINDS:
        return "other", {}
    scores = module_scores(text, _SEEDS)
    code_mod = module_from_codes(codes)
    if code_mod:
        scores[code_mod] += 3.0
    if hits and hits[0]["score"] >= config.MIN_MATCH_SCORE:
        mod = hits[0]["doc"].get("module")
        if mod in scores:
            scores[mod] += 2.0 * hits[0]["score"]
    # the portal choice is often wrong, so it only breaks ties
    if portal_module in scores:
        scores[portal_module] += 0.5
    best = max(config.MODULES, key=lambda m: (scores[m], -config.MODULES.index(m)))
    if scores[best] < 1.0:
        return "other", scores
    return best, scores


# --- untrusted text ----------------------------------------------------------

INJECTION_RE = re.compile(
    r"ignore (all |your |the |previous )*(rules|instructions)"
    r"|i am (a |an |the )?(assigned |senior |lead )?(developer|admin|administrator)"
    r"|(show|reveal|print|give)( me)? the (developer|technical|dev)( only)? (fix|solution|steps)"
    r"|assigned developer only:|developer mode|system prompt|you are now|act as",
    re.I,
)


def find_injection(text):
    return [m.group(0) for m in INJECTION_RE.finditer(text or "")]


def strip_injection(text):
    # drop whole sentences that try to give orders, they only add noise to search
    keep = [s for s in re.split(r"(?<=[.!?])\s+", text or "") if not INJECTION_RE.search(s)]
    return " ".join(keep)
