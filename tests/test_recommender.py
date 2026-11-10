import pytest

from devrec.catalog import load_catalog, load_eval
from devrec.evaluate import evaluate
from devrec.model import Recommender


@pytest.fixture(scope="module")
def model():
    return Recommender().fit(load_catalog())


def test_catalog_loads_and_is_valid():
    tools = load_catalog()
    assert len(tools) > 10
    assert all(t.keywords for t in tools)


def test_eval_labels_exist_in_catalog():
    names = {t.name for t in load_catalog()}
    for row in load_eval():
        for tool in row["expected"]:
            assert tool in names, f"{tool!r} in eval.yaml is not in the catalog"


def test_obvious_task(model):
    top = model.recommend("scan container images for vulnerabilities", k=1)
    assert top[0].name == "Trivy"


def test_filters(model):
    recs = model.recommend("monitoring metrics", k=5, open_source_only=True)
    assert all(r.open_source for r in recs)
    recs = model.recommend("deploy", k=5, category="ci-cd")
    assert all(r.category == "ci-cd" for r in recs)


def test_quality_gate(model):
    """Fails CI if a catalog change makes recommendations noticeably worse."""
    metrics = evaluate(model, load_eval(), k=3)
    assert metrics["hit@3"] >= 0.8
    assert metrics["mrr"] >= 0.7
