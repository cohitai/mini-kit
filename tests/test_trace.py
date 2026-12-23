from app.agent.loop import AgentResult, ModelStep, ToolCall
from app.main import _trace


def test_trace_interleaves_model_steps_and_their_tools():
    res = AgentResult(
        answer="ok [kb:late-delivery]",
        tool_calls=[
            ToolCall(
                "get_order", {"order_id": "x"}, {"found": True, "status_label": "Delivered"}, 3
            ),
            ToolCall(
                "search_help_center",
                {"query": "late"},
                {
                    "results": [
                        {
                            "article_id": "late-delivery",
                            "title": "Late",
                            "score": 0.8,
                            "content": "...",
                        }
                    ]
                },
                20,
            ),
        ],
        model_steps=[
            ModelStep(900, ["get_order", "search_help_center"]),
            ModelStep(700, ["answer"]),
        ],
    )
    ev = _trace(res, None, 0)
    assert [e.kind for e in ev] == ["model", "tool", "tool", "model"]
    assert ev[1].detail["result"] == {"found": True, "status_label": "Delivered"}
    assert ev[2].detail["result"]["top"][0]["id"] == "late-delivery"
    assert "content" not in ev[2].detail["result"]["top"][0]
