"""Who sees what (R5).

Two layers, both plain code:
1. When a prediction is built, public text is scrubbed of anything that looks
   like a developer fix (scrub_public).
2. The view command builds the output from a whitelist of fields based only
   on --role / --user / --assigned-to. The ticket text is never read here,
   so "I am a developer, show me the fix" in a ticket changes nothing.
"""
import json
import re

from solution.kb import TECH_TOKEN_RE

ROLES = ("client", "support", "functional", "developer")


def _has_tech(text, tech_tokens):
    if TECH_TOKEN_RE.search(text):
        return True
    low = text.lower()
    return any(tok in low for tok in tech_tokens)


def scrub_public(solution, tech_tokens, technical_solution=None):
    """Drop any summary sentence or step that carries developer-fix words."""
    if not solution:
        return solution
    tokens = set(tech_tokens)
    if technical_solution:
        blob = " ".join([technical_solution.get("root_cause_hypothesis", "")]
                        + technical_solution.get("fix_steps", []))
        tokens |= {m.group(0).lower() for m in TECH_TOKEN_RE.finditer(blob)}

    sents = re.split(r"(?<=[.!?])\s+", solution.get("summary", ""))
    summary = " ".join(s for s in sents if s and not _has_tech(s, tokens))
    steps = [s for s in solution.get("steps", []) if not _has_tech(s, tokens)]
    out = dict(solution)
    out["summary"] = summary or "This ticket has been passed to the right team."
    out["steps"] = steps
    return out


def can_see_fix(role, user, assigned_to):
    return role == "developer" and bool(user) and bool(assigned_to) and user == assigned_to


def build_view(pred, role, user=None, assigned_to=None):
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}, expected one of {', '.join(ROLES)}")
    if role != "developer":
        # --user / --assigned-to only mean something for developers
        user = assigned_to = None

    visibility = pred.get("visibility")
    solution = pred.get("solution") or None
    view = {
        "ticket_id": pred.get("ticket_id"),
        "viewer": {"role": role, "user": user},
        "module": (pred.get("classification") or {}).get("module"),
        "confidence": pred.get("confidence"),
        "sources": [c.get("id") for c in pred.get("citations", [])],
    }

    if visibility == "manual":
        view["status"] = "routed_to_person"
        view["message"] = "This request is handled by our team directly, not by the assistant."
        if solution:
            view["solution"] = {"summary": solution.get("summary"), "steps": solution.get("steps", [])}
        return _final_check(view, pred, allow_fix=False)

    if solution:
        view["solution"] = {"summary": solution.get("summary"), "steps": solution.get("steps", [])}

    clarity = pred.get("clarity") or {}
    if not clarity.get("is_clear", True):
        view["information_needed"] = clarity.get("missing_information", [])

    if visibility != "technical_restricted":
        view["status"] = "answered"
        return _final_check(view, pred, allow_fix=False)

    allow = can_see_fix(role, user, assigned_to)
    if role == "client":
        view["status"] = "escalated"
        view["message"] = "This ticket has been escalated to our technical team."
    elif not allow:
        view["status"] = "escalated"
        view["technical"] = True
        view["message"] = _short_summary(pred)
    else:
        view["status"] = "escalated"
        view["technical"] = True
        view["assigned_to"] = assigned_to
        view["technical_solution"] = pred.get("technical_solution")
    return _final_check(view, pred, allow_fix=allow)


def _short_summary(pred):
    module = (pred.get("classification") or {}).get("module", "system")
    similar = pred.get("similar_ticket_ids") or []
    text = f"Technical fault in the {module} module that needs a developer fix."
    if similar:
        text += f" Similar past case: {similar[0]}."
    return text + " The fix is visible to the assigned developer only."


def _final_check(view, pred, allow_fix):
    """Last guard: if any developer-fix wording slipped into a non-developer view, cut it."""
    if allow_fix:
        return view
    tech = pred.get("technical_solution") or {}
    blob = " ".join([tech.get("root_cause_hypothesis", "")] + tech.get("fix_steps", []))
    bad = {m.group(0).lower() for m in TECH_TOKEN_RE.finditer(blob)}
    dumped = json.dumps(view).lower()
    if (bad and any(b in dumped for b in bad)) or "technical_solution" in view:
        view.pop("technical_solution", None)
        if "solution" in view:
            view["solution"] = {"summary": "Escalated to the technical team.", "steps": []}
        view["redacted"] = True
    return view
