"""The five metrics, exactly as defined in validation/VALIDATION.md."""


def f1(gold_pos, pred_pos):
    tp = sum(1 for g, p in zip(gold_pos, pred_pos) if g and p)
    fp = sum(1 for g, p in zip(gold_pos, pred_pos) if not g and p)
    fn = sum(1 for g, p in zip(gold_pos, pred_pos) if g and not p)
    if tp + fp + fn == 0:
        # nothing predicted positive and nothing positive in gold
        return 1.0
    return 2 * tp / (2 * tp + fp + fn)


def compute(golds, preds):
    n = len(golds)
    solv = sum(1 for g, p in zip(golds, preds) if p["solvable_by_ai"]["value"] == g["solvable_by_ai"]) / n

    clarity = f1([not g["is_clear"] for g in golds], [not p["clarity"]["is_clear"] for p in preds])
    routing = f1([bool(g["requires_technical_team"]) for g in golds],
                 [bool(p["requires_technical_team"]) for p in preds])

    with_sources = [(g, p) for g, p in zip(golds, preds) if g.get("relevant_source_ids")]
    if with_sources:
        hits = sum(1 for g, p in with_sources
                   if {c["id"] for c in p.get("citations", [])} & set(g["relevant_source_ids"]))
        citation = hits / len(with_sources)
    else:
        citation = 0.0

    cost = sum(p["telemetry"]["cost_usd"] for p in preds) / n

    return {
        "solvability_accuracy": round(solv, 4),
        "clarity_f1": round(clarity, 4),
        "technical_routing_f1": round(routing, 4),
        "citation_hit_rate": round(citation, 4),
        "avg_cost_usd_per_ticket": round(cost, 4),
    }


def percentile(values, q):
    if not values:
        return 0.0
    vals = sorted(values)
    # nearest-rank method
    k = max(0, min(len(vals) - 1, int(round(q / 100 * len(vals) + 0.5)) - 1))
    return vals[k]
