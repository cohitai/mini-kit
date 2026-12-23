import importlib.util
import json
from pathlib import Path

from app.agent.loop import AgentResult, ToolCall
from app.kb import CITATION, KB_DIR, load_chunks, parse

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "retrieval_eval", ROOT / "scripts" / "retrieval_eval.py"
)
retrieval_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retrieval_eval)

ARTICLE_IDS = {p.stem for p in KB_DIR.glob("*.md")}


def test_articles_are_well_formed():
    assert len(ARTICLE_IDS) >= 60
    for path in KB_DIR.glob("*.md"):
        meta, sections = parse(path)
        assert meta["id"] == path.stem, path.name
        assert meta["title"] and sections, path.name


def test_cross_references_resolve():
    for path in KB_DIR.glob("*.md"):
        dangling = set(CITATION.findall(path.read_text())) - ARTICLE_IDS
        assert not dangling, (path.name, dangling)


def test_retrieval_questions_cover_every_article():
    questions = retrieval_eval.load_questions()
    assert all(set(q["relevant"]) <= ARTICLE_IDS for q in questions)
    assert {q["relevant"][0] for q in questions} == ARTICLE_IDS
    assert len({q["question"] for q in questions}) == len(questions)


def test_agent_templates_expect_real_articles():
    for f in (ROOT / "evals" / "templates").glob("*.jsonl"):
        for line in f.read_text().splitlines():
            assert set(json.loads(line).get("expect_articles", [])) <= ARTICLE_IDS


def test_retrieval_metrics():
    assert retrieval_eval.to_articles(["a", "b", "a", "c"]) == ["a", "b", "c"]
    assert retrieval_eval.first_hit(["a", "b", "c"], ["c", "x"]) == 3
    assert retrieval_eval.first_hit(["a"], ["x"]) is None
    m = retrieval_eval.metrics([1, 2, None, 6])
    assert m == {
        "n": 4,
        "recall@1": 0.25,
        "recall@5": 0.5,
        "mrr@10": round((1 + 0.5 + 1 / 6) / 4, 4),
    }


def test_bm25_finds_an_obvious_article():
    rank = retrieval_eval.bm25_ranker(load_chunks())
    assert rank("how do I pay with boleto")[0] == "boleto"


def test_only_retrieved_citations_count():
    search = ToolCall("search_help_center", {}, {"results": [{"article_id": "boleto"}]})
    res = AgentResult(answer="See [kb:boleto] and [kb:made-up].", tool_calls=[search])
    assert res.retrieved == ["boleto"]
    assert res.citations == ["boleto"]
