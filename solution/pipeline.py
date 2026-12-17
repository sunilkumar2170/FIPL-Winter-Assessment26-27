"""One ticket in, one prediction out.

Order of work:
  1. clean the text (drop injection sentences), pull out error codes
  2. search the knowledge base: whole ticket + each sentence on its own
     (some tickets mention two different problems)
  3. R1 scope, R6 module, R2 clarity
  4. pick answer sources, decide R4 (developer?) from what those sources say
  5. build public solution + private technical fix, scrub the public part
  6. confidence from evidence, telemetry
"""
import re
import time

from solution import config, llm
from solution.decisions import (check_clarity, check_scope, classify_module, find_injection,
                                strip_injection, suggest_rewrite)
from solution.privacy import scrub_public
from solution.retrieval import Searcher
from solution.text import error_codes, sentences, tokenize

SEGMENT_MIN = 0.45      # a single sentence must match this well to count as its own issue
SUPPORT_RATIO = 0.45    # extra citations need at least this share of the top score
MODULE_MISMATCH = 0.8   # penalty for sources from a different module than the ticket
MAX_ISSUES = 3

COMPONENT_RE = re.compile(r"\b[a-z]+(?:-[a-z]+)*-(?:worker|handler|renderer|spooler|refresher|cache)\b")

# signs of a code/server fault even when nothing in the KB matches
TECH_SIGNS = re.compile(r"\b(after|since) (the )?(update|upgrade|patch)\b|\bcrash\w*\b|\btimeout\b"
                        r"|\bserver error\b|\b500\b|\bdeadlock\b", re.I)


class Assistant:
    def __init__(self, searcher=None):
        self.searcher = searcher or Searcher.load()

    def predict(self, ticket):
        start = time.perf_counter()
        try:
            pred = self._predict(ticket)
        except Exception as e:  # never drop a ticket - hand it to a person instead
            pred = fallback_prediction(ticket.get("ticket_id", "UNKNOWN"), f"{e.__class__.__name__}: {e}")
        pred["telemetry"]["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return pred

    # ------------------------------------------------------------------
    def _predict(self, ticket):
        tid = ticket["ticket_id"]
        subject = ticket.get("subject") or ""
        description = ticket.get("description") or ""
        attachments = ticket.get("attachments_text") or ""

        raw = " ".join(x for x in (subject, description, attachments) if x)
        injection = find_injection(raw)
        clean_desc = strip_injection(description)
        text = " ".join(x for x in (subject, clean_desc, strip_injection(attachments)) if x)
        codes = error_codes(raw)
        unknown_codes = [c for c in codes if c not in self.searcher.known_codes]

        hits, _ = self.searcher.search(text, codes, top_k=10)

        solvable, solv_conf, solv_reason, scope_kind = check_scope(text, hits)
        module, mod_scores = classify_module(text, codes, ticket.get("module"), hits, scope_kind)
        hits = self._rerank(hits, module)

        best_hit = hits[0] if hits and hits[0]["score"] >= config.MIN_MATCH_SCORE else None
        is_clear, missing, vague = check_clarity(subject, clean_desc, codes, best_hit)
        rewrite = None if is_clear else suggest_rewrite(subject, clean_desc, module, missing, codes,
                                                        is_fault=solvable)

        issues, supporting = ([], []) if not solvable else self._pick_sources(text, codes, hits, module,
                                                                              unknown_codes)
        similar = [h["id"] for h in hits if h["doc"]["source_type"] == "ticket"
                   and h["score"] >= config.MIN_MATCH_SCORE][:3]

        if not solvable:
            pred = self._manual(tid, module, solv_conf, solv_reason, hits, similar)
        else:
            pred = self._answer(tid, subject, module, issues, supporting, similar, text, is_clear,
                                missing, vague, solv_conf, solv_reason, unknown_codes)

        pred["clarity"] = {"is_clear": is_clear, "missing_information": missing,
                           "suggested_rewrite": rewrite}
        pred["debug"] = {
            "error_codes": codes,
            "unknown_error_codes": unknown_codes,
            "scope_rule": scope_kind,
            "injection_suspected": injection,
            "module_scores": {k: round(v, 3) for k, v in mod_scores.items()},
            "top_hits": [{"key": h["key"], "score": h["score"], "code_hit": h["code_hit"]}
                         for h in hits[:5]],
            "issues": [h["key"] for h in issues],
        }
        return pred

    # ------------------------------------------------------------------
    def _rerank(self, hits, module):
        out = []
        for h in hits:
            h = dict(h)
            doc_mod = h["doc"].get("module")
            if module != "other" and doc_mod not in (module, "other") and not h["code_hit"]:
                h["score"] = round(h["score"] * MODULE_MISMATCH, 4)
            out.append(h)
        out.sort(key=lambda h: (-h["score"], h["key"]))
        return out

    @staticmethod
    def _answerable(h):
        # prose paragraphs of the notes give background, not a fix
        d = h["doc"]
        return d["source_type"] == "ticket" or d.get("is_faq")

    def _pick_sources(self, text, codes, hits, module, unknown_codes):
        threshold = config.MIN_MATCH_SCORE
        if unknown_codes and not any(h["code_hit"] for h in hits[:3]):
            # the ticket has an error code we have never seen. Known fixes are
            # mostly tied to their codes, so ask for a stronger text match.
            threshold = config.STRONG_MATCH_SCORE

        answer_hits = [h for h in hits if self._answerable(h)]
        issues = []
        if answer_hits and answer_hits[0]["score"] >= threshold:
            issues.append(answer_hits[0])

        # each sentence on its own - catches a second problem in the same ticket
        for sent in sentences(text):
            if len(tokenize(sent, drop_negated=True)) < 3:
                continue
            seg_hits, _ = self.searcher.search(sent, error_codes(sent), top_k=3)
            seg_hits = [h for h in self._rerank(seg_hits, module) if self._answerable(h)]
            if not seg_hits:
                continue
            h = seg_hits[0]
            if h["score"] >= max(SEGMENT_MIN, threshold) and h["key"] not in {i["key"] for i in issues}:
                if not issues or h["id"] != issues[0]["id"] or h["doc"]["source_type"] == "module_note":
                    issues.append(h)
            if len(issues) >= MAX_ISSUES:
                break

        supporting = []
        if issues:
            top = issues[0]["score"]
            used = {i["key"] for i in issues}
            for h in answer_hits[1:6]:
                if h["key"] in used:
                    continue
                if h["score"] >= max(threshold + 0.05, SUPPORT_RATIO * top):
                    supporting.append(h)
        return issues, supporting[:2]

    # ------------------------------------------------------------------
    def _manual(self, tid, module, solv_conf, reason, hits, similar):
        cites = []
        top = hits[0] if hits else None
        if top and top["doc"]["out_of_scope"] and top["score"] >= config.MIN_MATCH_SCORE - 0.05:
            cites.append(_citation(top))
        pred = base_prediction(tid)
        pred.update({
            "solvable_by_ai": {"value": False, "confidence": round(solv_conf, 2), "reason": reason},
            "classification": {"module": module},
            "requires_technical_team": False,
            "visibility": "manual",
            "solution": None,
            "technical_solution": None,
            "citations": cites,
            "similar_ticket_ids": similar,
            "confidence": round(solv_conf, 2),
        })
        return pred

    def _answer(self, tid, subject, module, issues, supporting, similar, text, is_clear, missing,
                vague, solv_conf, solv_reason, unknown_codes):
        pred = base_prediction(tid)
        tech_docs = [h["doc"] for h in issues if h["doc"]["requires_dev"]]
        needs_dev = bool(tech_docs)

        if not issues:
            needs_dev = bool(TECH_SIGNS.search(text))
            steps = []
            if missing:
                steps.append("Please send: " + "; ".join(missing[:3]) + ".")
            steps += ["Support collects the document reference, screenshots and dates of the problem.",
                      "Functional support investigates; no change is made until the cause is confirmed."]
            solution = {
                "summary": "No documented fix in our knowledge base matches this ticket, so we are not "
                           "guessing an answer. It has been passed to functional support to investigate.",
                "steps": steps,
                "audience": "support",
            }
            technical = None
            if needs_dev:
                technical = {"root_cause_hypothesis": "Unknown. Ticket mentions signs of a software fault "
                                                      "but no matching past case was found.",
                             "fix_steps": ["Reproduce on a test copy and check the application logs."],
                             "affected_components": [module]}
            confidence = 0.15 if is_clear else 0.1
            if unknown_codes:
                solv_reason = f"Support problem, but error {unknown_codes[0]} is not in our knowledge base."
        else:
            solution, technical = self._compose(issues, needs_dev, missing, is_clear)
            confidence = self._confidence(issues, supporting, is_clear, vague)

        solution = scrub_public(solution, self.searcher.tech_tokens, technical)

        # optional polish of the public text, never sees the developer fix
        model = llm.model_name()
        in_tok = out_tok = 0
        if issues and llm.enabled():
            polished, in_tok, out_tok = llm.polish(subject, solution["summary"], solution["steps"])
            if polished:
                solution["summary"] = polished
                solution = scrub_public(solution, self.searcher.tech_tokens, technical)

        cites = [_citation(h) for h in issues + supporting]
        seen, uniq = set(), []
        for c in cites:
            if c["id"] not in seen:
                seen.add(c["id"])
                uniq.append(c)

        pred.update({
            "solvable_by_ai": {"value": True, "confidence": round(solv_conf, 2), "reason": solv_reason},
            "classification": {"module": module},
            "requires_technical_team": needs_dev,
            "visibility": "technical_restricted" if needs_dev else "direct",
            "solution": solution,
            "technical_solution": technical,
            "citations": uniq,
            "similar_ticket_ids": similar,
            "confidence": round(confidence, 2),
        })
        pred["telemetry"].update({"input_tokens": in_tok, "output_tokens": out_tok,
                                  "cost_usd": round(llm.cost(in_tok, out_tok), 6), "model": model})
        return pred

    def _compose(self, issues, needs_dev, missing, is_clear):
        summary_parts, steps = [], []
        if not is_clear and missing:
            steps.append("Please send: " + "; ".join(missing[:3]) + ".")

        for h in issues:
            d = h["doc"]
            ref = d["id"]
            if d["requires_dev"]:
                summary_parts.append(f"This looks like a known technical fault (similar to {ref}) "
                                     f"and has been escalated to the technical team.")
                # public sentences that came after the developer part, e.g. "Support retries one bill"
                if d["public_text"]:
                    steps.extend(s for s in sentences(d["public_text"])[1:])
                continue
            lead = "Likely cause" if is_clear else "Possible cause, to be confirmed"
            if d["source_type"] == "ticket":
                first = sentences(d["public_text"])[:1]
                summary_parts.append(f"{lead} (as in {ref}): {first[0] if first else d['root_cause']}")
            else:
                summary_parts.append(f"Known case from the {ref} notes: {d['problem'].rstrip('.')}.")
            steps.extend(d["public_steps"])

        if needs_dev:
            steps.append("Avoid repeating the action until the technical team confirms the fix.")

        technical = None
        if needs_dev:
            causes, fix_steps, comps = [], [], []
            for h in issues:
                d = h["doc"]
                if not d["requires_dev"]:
                    continue
                causes.append(f"{d['root_cause']} (per {d['id']})")
                fix_steps.extend(d["tech_steps"])
                if d["tech_text"]:
                    fix_steps.append(f"Full note from {d['id']}: {d['tech_text']}")
                comps.extend(COMPONENT_RE.findall(d["tech_text"] + " " + " ".join(d["tech_steps"])))
            technical = {
                "root_cause_hypothesis": " ".join(causes),
                "fix_steps": list(dict.fromkeys(fix_steps)),
                "affected_components": sorted(set(comps)),
            }

        audience = "client"
        roles = {h["doc"]["role"] for h in issues if not h["doc"]["requires_dev"]
                 and h["doc"]["source_type"] == "ticket"}
        if "functional" in roles:
            audience = "functional"
        elif "support" in roles:
            audience = "support"

        solution = {"summary": " ".join(summary_parts),
                    "steps": list(dict.fromkeys(s.strip() for s in steps if s.strip())),
                    "audience": audience}
        return solution, technical

    @staticmethod
    def _confidence(issues, supporting, is_clear, vague):
        """Evidence based, no model self-rating.

        Start from how well the best source matched, then adjust for:
        exact error-code match, a second source agreeing, and ticket quality.
        """
        top = issues[0]
        conf = 0.25 + 0.6 * min(top["score"], 1.0)
        if top["code_hit"]:
            conf += 0.08
        if supporting and supporting[0]["doc"].get("module") == top["doc"].get("module"):
            conf += 0.04
        if not is_clear:
            conf *= 0.7
        if vague:
            conf *= 0.8
        return max(0.05, min(conf, 0.95))


def _citation(h):
    d = h["doc"]
    quote = (d["problem"] or d["title"])[:200]
    return {"source_type": d["source_type"], "id": d["id"], "relevance": round(min(h["score"], 1.0), 2),
            "quote": quote}


def base_prediction(tid):
    return {
        "ticket_id": tid,
        "solvable_by_ai": {"value": False, "confidence": 0.0, "reason": ""},
        "clarity": {"is_clear": False, "missing_information": [], "suggested_rewrite": None},
        "classification": {"module": "other"},
        "requires_technical_team": False,
        "visibility": "manual",
        "solution": None,
        "technical_solution": None,
        "citations": [],
        "similar_ticket_ids": [],
        "confidence": 0.0,
        "telemetry": {"latency_ms": 0.0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
                      "model": llm.model_name()},
    }


def fallback_prediction(tid, error):
    pred = base_prediction(tid)
    pred["solvable_by_ai"]["reason"] = "Could not process this ticket automatically; sent to a person."
    pred["clarity"]["suggested_rewrite"] = "Please resend the ticket with the module, the exact error and the document number."
    pred["clarity"]["missing_information"] = ["ticket could not be read"]
    pred["debug"] = {"error": error[:300]}
    return pred
