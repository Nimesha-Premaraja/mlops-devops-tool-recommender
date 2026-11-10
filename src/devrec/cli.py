"""Command-line interface: devrec train | recommend | evaluate | list | history."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .catalog import DEFAULT_CATALOG, DEFAULT_EVAL, file_hash, load_catalog, load_eval
from .evaluate import evaluate
from .model import Recommender

HOME = Path(os.environ.get("DEVREC_HOME", Path.home() / ".devrec"))
MODEL_PATH = HOME / "model.joblib"
METRICS_PATH = HOME / "metrics.json"
RUNS_PATH = HOME / "runs.jsonl"


# ---------- helpers ----------

def _train_and_save(catalog_path, eval_path, k: int) -> dict:
    tools = load_catalog(catalog_path)
    model = Recommender().fit(tools)
    metrics = evaluate(model, load_eval(eval_path), k=k)

    model.metadata = {
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "devrec_version": __version__,
        "catalog_hash": file_hash(catalog_path),
        "eval_hash": file_hash(eval_path),
        "n_tools": len(tools),
        "algorithm": "tfidf-cosine",
    }
    HOME.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)

    summary = {**model.metadata, **{m: v for m, v in metrics.items() if m != "failures"}}
    METRICS_PATH.write_text(json.dumps({**summary, "failures": metrics["failures"]}, indent=2))
    with open(RUNS_PATH, "a", encoding="utf-8") as f:   # lightweight experiment log
        f.write(json.dumps(summary) + "\n")
    return {**summary, "failures": metrics["failures"]}


def _load_or_train() -> Recommender:
    if not MODEL_PATH.exists():
        print("No trained model found, training one now...", file=sys.stderr)
        _train_and_save(DEFAULT_CATALOG, DEFAULT_EVAL, k=3)
    return Recommender.load(MODEL_PATH)


def _print_metrics(m: dict) -> None:
    k = m["k"]
    print(f"  tasks evaluated : {m['n_tasks']}")
    print(f"  hit@1           : {m['hit@1']:.3f}")
    print(f"  hit@{k}           : {m[f'hit@{k}']:.3f}")
    print(f"  MRR             : {m['mrr']:.3f}")
    if m.get("failures"):
        print(f"\n  Misses ({len(m['failures'])}):")
        for f in m["failures"]:
            print(f"   - {f['task']!r}\n       expected {f['expected']}, got {f['got']}")


# ---------- commands ----------

def cmd_train(args) -> int:
    result = _train_and_save(args.catalog, args.eval, args.k)
    print(f"Model {result['model_version']} trained on {result['n_tools']} tools "
          f"(catalog {result['catalog_hash']})")
    _print_metrics(result)
    print(f"\nSaved to {MODEL_PATH}")
    if args.min_mrr is not None and result["mrr"] < args.min_mrr:
        print(f"\nQuality gate FAILED: MRR {result['mrr']} < {args.min_mrr}", file=sys.stderr)
        return 1
    return 0


def cmd_recommend(args) -> int:
    model = _load_or_train()
    task = " ".join(args.task)
    recs = model.recommend(task, k=args.top, category=args.category,
                           open_source_only=args.open_source)
    if args.json:
        print(json.dumps([r.to_dict() for r in recs], indent=2))
        return 0
    if not recs:
        print("No matching tool found. Try describing the task differently, "
              "or add a tool to the catalog.")
        return 1
    print(f'\nTask: "{task}"\n')
    for i, r in enumerate(recs, 1):
        oss = "open source" if r.open_source else "commercial"
        print(f"  {i}. {r.name}  [{r.category}, {oss}]  score={r.score:.2f}")
        print(f"     {r.description}")
        if r.matched_terms:
            print(f"     matched: {', '.join(r.matched_terms)}")
        print()
    return 0


def cmd_evaluate(args) -> int:
    model = _load_or_train()
    metrics = evaluate(model, load_eval(args.eval), k=args.k)
    print(f"Evaluating model {model.metadata.get('model_version', '?')}")
    _print_metrics(metrics)
    return 0


def cmd_list(args) -> int:
    tools = load_catalog(args.catalog)
    if args.category:
        tools = [t for t in tools if t.category == args.category]
    by_cat: dict[str, list] = {}
    for t in tools:
        by_cat.setdefault(t.category, []).append(t.name)
    for cat in sorted(by_cat):
        print(f"{cat}: {', '.join(sorted(by_cat[cat]))}")
    return 0


def cmd_history(args) -> int:
    if not RUNS_PATH.exists():
        print("No training runs yet. Run `devrec train` first.")
        return 0
    rows = [json.loads(line) for line in RUNS_PATH.read_text().splitlines() if line.strip()]
    print(f"{'version':<17} {'catalog':<13} {'tools':>5} {'hit@1':>6} {'MRR':>6}")
    for r in rows[-args.last:]:
        print(f"{r['model_version']:<17} {r['catalog_hash']:<13} {r['n_tools']:>5} "
              f"{r['hit@1']:>6.3f} {r['mrr']:>6.3f}")
    return 0


# ---------- parser ----------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="devrec",
                                description="Recommend DevOps tools for a task.")
    p.add_argument("--version", action="version", version=f"devrec {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="build the model and evaluate it")
    t.add_argument("--catalog", default=DEFAULT_CATALOG, help="path to tools.yaml")
    t.add_argument("--eval", default=DEFAULT_EVAL, help="path to eval.yaml")
    t.add_argument("-k", type=int, default=3)
    t.add_argument("--min-mrr", type=float, help="fail (exit 1) if MRR is below this")
    t.set_defaults(func=cmd_train)

    r = sub.add_parser("recommend", aliases=["rec"], help="recommend tools for a task")
    r.add_argument("task", nargs="+", help="describe what you need to do")
    r.add_argument("-n", "--top", type=int, default=3, help="number of results")
    r.add_argument("-c", "--category", help="only this category (see `devrec list`)")
    r.add_argument("--open-source", action="store_true", help="only open-source tools")
    r.add_argument("--json", action="store_true", help="machine-readable output")
    r.set_defaults(func=cmd_recommend)

    e = sub.add_parser("evaluate", help="evaluate the current model")
    e.add_argument("--eval", default=DEFAULT_EVAL)
    e.add_argument("-k", type=int, default=3)
    e.set_defaults(func=cmd_evaluate)

    ls = sub.add_parser("list", help="list tools in the catalog")
    ls.add_argument("--catalog", default=DEFAULT_CATALOG)
    ls.add_argument("-c", "--category")
    ls.set_defaults(func=cmd_list)

    h = sub.add_parser("history", help="show past training runs")
    h.add_argument("--last", type=int, default=10)
    h.set_defaults(func=cmd_history)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
