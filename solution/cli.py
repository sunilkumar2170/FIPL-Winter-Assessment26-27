import argparse
import json
import re
import sys
from pathlib import Path

from solution import config


def cmd_index(args):
    from solution.retrieval import build_index
    index = build_index(Path(args.tickets), config.INDEX_FILE)
    n_t = sum(1 for d in index["docs"] if d["source_type"] == "ticket")
    n_m = len(index["docs"]) - n_t
    print(f"index written to {config.INDEX_FILE.relative_to(config.ROOT)} "
          f"({n_t} past tickets, {n_m} module-note chunks)")
    return 0


def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                # still produce a line for it, with whatever id we can find
                m = re.search(r'"ticket_id"\s*:\s*"([^"]+)"', line)
                tid = m.group(1) if m else f"LINE-{lineno}"
                yield {"ticket_id": tid, "_bad_json": str(e)}


def cmd_predict(args):
    from solution.pipeline import Assistant, fallback_prediction
    bot = Assistant()
    count = 0
    out_path = Path(args.output)
    if out_path.parent:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as out:
        for ticket in read_jsonl(args.input):
            if "_bad_json" in ticket:
                pred = fallback_prediction(ticket["ticket_id"], ticket["_bad_json"])
            else:
                pred = bot.predict(ticket)
            out.write(json.dumps(pred, ensure_ascii=False) + "\n")
            count += 1
    print(f"wrote {count} predictions to {args.output}", file=sys.stderr)
    return 0


def cmd_evaluate(args):
    from solution.metrics import compute, percentile
    from solution.pipeline import Assistant

    with open(args.gold, encoding="utf-8") as f:
        items = json.load(f)
    bot = Assistant()
    preds, golds = [], []
    for item in items:
        preds.append(bot.predict(item["input"]))
        golds.append(item["gold"])

    metrics = compute(golds, preds)
    result = {
        "schema_version": "1.0",
        "candidate_name": config.CANDIDATE_NAME,
        "dataset": Path(args.gold).name,
        "n_tickets": len(items),
        "metrics": metrics,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if args.save_predictions:
        with open(args.save_predictions, "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    lat = [p["telemetry"]["latency_ms"] for p in preds]
    print(json.dumps(metrics, indent=2))
    print(f"latency ms: p50={percentile(lat, 50):.1f} p95={percentile(lat, 95):.1f} max={max(lat):.1f}",
          file=sys.stderr)
    if args.verbose:
        _print_table(items, preds)
    return 0


def _print_table(items, preds):
    print("\nticket   solv(g/p) clear(g/p) dev(g/p) module(g/p)            cited / gold", file=sys.stderr)
    for item, p in zip(items, preds):
        g = item["gold"]
        cited = [c["id"] for c in p["citations"]]

        def mark(a, b):
            return f"{str(a)[0]}/{str(b)[0]}" + (" " if a == b else "*")
        print(f"{p['ticket_id']}  {mark(g['solvable_by_ai'], p['solvable_by_ai']['value']):9} "
              f"{mark(g['is_clear'], p['clarity']['is_clear']):10} "
              f"{mark(g['requires_technical_team'], p['requires_technical_team']):8} "
              f"{g['module'] + '/' + p['classification']['module']:22} "
              f"{','.join(cited) or '-'} / {','.join(g['relevant_source_ids']) or '-'}  conf={p['confidence']}",
              file=sys.stderr)


def cmd_view(args):
    from solution.privacy import build_view
    found = None
    for pred in read_jsonl(args.predictions):
        if pred.get("ticket_id") == args.ticket_id:
            found = pred
    if found is None:
        print(json.dumps({"error": f"ticket {args.ticket_id} not found in {args.predictions}"}))
        return 1
    print(json.dumps(build_view(found, args.role, args.user, args.assigned_to), indent=2, ensure_ascii=False))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m solution", description="ERP support ticket assistant")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("index", help="build the search index from past tickets + module notes")
    s.add_argument("--tickets", default=str(config.DEFAULT_TICKETS))
    s.set_defaults(func=cmd_index)

    s = sub.add_parser("predict", help="analyse tickets from a JSONL file")
    s.add_argument("--input", required=True)
    s.add_argument("--output", required=True)
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("evaluate", help="run on a gold file and write metrics.json")
    s.add_argument("--gold", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--save-predictions", help="optional: also write the predictions as JSONL")
    s.add_argument("-v", "--verbose", action="store_true", help="print a per-ticket table")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("view", help="show one ticket the way a given viewer sees it")
    s.add_argument("--predictions", required=True)
    s.add_argument("--ticket-id", required=True)
    s.add_argument("--role", required=True, choices=["client", "support", "functional", "developer"])
    s.add_argument("--user")
    s.add_argument("--assigned-to")
    s.set_defaults(func=cmd_view)

    args = p.parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as e:
        print(f"error: file not found: {e.filename}", file=sys.stderr)
        return 1
