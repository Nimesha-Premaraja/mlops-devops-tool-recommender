# devrec: DevOps tool recommender (CLI)

Describe a task in plain English, get the DevOps tools that fit it.

```bash
$ devrec rec "I need to roll back a bad deployment on kubernetes"

  1. Argo Rollouts  [ci-cd, open source]  score=0.21
     Progressive delivery controller for Kubernetes supporting canary and blue-green ...
     matched: kubernetes, deployment
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Commands

| Command | What it does |
|---|---|
| `devrec train` | Build the model from the catalog, evaluate it, save it and log the run |
| `devrec train --min-mrr 0.85` | Same, but exit 1 if quality drops below the threshold (use in CI) |
| `devrec rec "<task>"` | Recommend tools (`-n 5`, `-c monitoring`, `--open-source`, `--json`) |
| `devrec evaluate` | Score the current model against the labeled eval set |
| `devrec list [-c category]` | Show the tool catalog |
| `devrec history` | Show past training runs and their metrics |

Models, metrics and run history are stored in `~/.devrec` (override with `DEVREC_HOME`).

## How it works

1. **Data**: `src/devrec/data/tools.yaml` is the tool catalog; `eval.yaml` holds labeled
   task → correct-tool pairs.
2. **Model**: TF-IDF (unigrams + bigrams) over each tool's name, description and keywords;
   tasks are matched by cosine similarity. Matched terms are shown so results are explainable.
3. **Evaluation**: hit@1, hit@k and MRR on the eval set. Misses are listed so you know what to fix.
4. **Versioning**: every model records a timestamp version and a hash of the catalog and eval
   data it was built from; each run is appended to `runs.jsonl`.

## Improving the model

The loop is: run `devrec train`, read the misses, improve the catalog (or the model),
retrain, compare with `devrec history`. Add tests with `pytest`.

## Roadmap

- [ ] Sentence-embedding model (handles synonyms like "monitor" vs "monitoring")
- [ ] MLflow for experiment tracking, DVC for data versioning
- [ ] GitHub Actions: run tests + quality gate on every PR
- [ ] Feedback command (`devrec feedback`) to collect labels from users
- [ ] LLM re-ranking with explanations
