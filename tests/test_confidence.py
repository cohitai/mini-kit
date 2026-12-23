import math
from types import SimpleNamespace

from app.agent import confidence
from app.agent.loop import AgentResult, ModelStep, ToolCall, _token_logprobs


def test_calibration_curve_interpolates_and_clips():
    xs, ys = [0.2, 0.6, 0.9], [0.1, 0.5, 0.95]
    assert confidence.calibrate(0.0, xs, ys) == 0.1
    assert confidence.calibrate(1.0, xs, ys) == 0.95
    assert math.isclose(confidence.calibrate(0.4, xs, ys), 0.3)


def test_features_from_an_answer():
    res = AgentResult(
        answer="I cannot see that. See [kb:late-delivery].",
        tool_calls=[
            ToolCall("get_order", {}, {"found": True}),
            ToolCall(
                "search_help_center",
                {},
                {
                    "results": [
                        {"article_id": "late-delivery", "score": 0.8},
                        {"article_id": "track-order", "score": 0.6},
                    ]
                },
            ),
        ],
        model_steps=[
            ModelStep(1, ["get_order"]),
            ModelStep(1, ["answer"], mean_logprob=-0.1, min_logprob=-2.0),
        ],
    )
    f = confidence.features(res)
    assert f["order_found"] == 1 and f["citations"] == 1 and f["hedges"] == 1
    assert math.isclose(f["score_gap"], 0.2) and f["mean_logprob"] == -0.1


def test_score_features_with_a_plain_json_model():
    m = {
        "features": ["mean_logprob"],
        "mean": [0.0],
        "std": [1.0],
        "coef": [2.0],
        "intercept": 0.0,
        "calibration": {"x": [], "y": []},
    }
    assert confidence.score_features({"mean_logprob": 0.0}, m) == 0.5
    assert confidence.score_features({"mean_logprob": 3.0}, m) > 0.99


def test_token_logprobs_tolerates_missing_data():
    tok = SimpleNamespace(logprob=-0.5)
    with_lp = SimpleNamespace(choices=[SimpleNamespace(logprobs=SimpleNamespace(content=[tok]))])
    assert _token_logprobs(with_lp) == [-0.5]
    assert _token_logprobs(SimpleNamespace(choices=[SimpleNamespace(logprobs=None)])) == []
