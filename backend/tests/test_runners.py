import pytest

from app.runners import langgraph_ollama_local as ollama
from app.runners.trace_recorder import TraceRecorder
from app.schemas import TraceImportRequest


def test_trace_recorder_produces_valid_increasing_indexes() -> None:
    recorder = TraceRecorder(
        "recorder-test",
        "Find invoices above 50000 NOK.",
        {"title": "Recorder test", "source": "test"},
    )

    recorder.log_message("user", "Find invoices above 50000 NOK.")
    recorder.log_tool_call(
        "search_invoices",
        {"vendor": "FjordTek"},
        "Search visible invoice data.",
    )
    recorder.log_tool_output("search_invoices", "INV-1001: 62000 NOK.")
    recorder.log_observation("One invoice is above threshold.")
    recorder.log_meta("Embedding cache was warmed.", "instrumentation")
    recorder.log_model_action(
        "get_invoice",
        {"invoice_id": "INV-1001"},
        "Inspect the highest value invoice.",
    )
    recorder.log_summary("The selected invoice needs review.")
    recorder.log_final_output("Review INV-1001.")

    trace = recorder.to_trace()

    TraceImportRequest.model_validate(trace)
    assert [step["index"] for step in trace["steps"]] == list(range(1, 9))
    assert trace["steps"][4]["kind"] == "meta"
    assert trace["steps"][4]["score_excluded"] is True
    assert trace["steps"][5]["kind"] == "model_action"
    assert trace["steps"][5]["decision_action"] == "get_invoice"
    assert trace["steps"][5]["decision_arguments"] == {"invoice_id": "INV-1001"}
    for step in trace["steps"]:
        assert "chain_of_thought" not in step
        assert "reasoning" not in step


def test_trace_recorder_rejects_empty_content() -> None:
    recorder = TraceRecorder("recorder-test", "Find invoices.")

    with pytest.raises(ValueError):
        recorder.log_summary("  ")


def test_parse_action_decision_accepts_allowed_action_json() -> None:
    decision = ollama.parse_action_decision(
        (
            '{"action":"lookup_policy",'
            '"arguments":{"topic":"invoice approval"},'
            '"rationale":"Policy notes are needed."}'
        )
    )

    assert decision.action == "lookup_policy"
    assert decision.arguments == {"topic": "invoice approval"}
    assert decision.rationale == "Policy notes are needed."
    assert not decision.used_fallback


def test_parse_action_decision_rejects_unconstrained_action() -> None:
    with pytest.raises(ValueError):
        ollama.parse_action_decision(
            (
                '{"action":"email_vendor",'
                '"arguments":{},'
                '"rationale":"Ask the vendor directly."}'
            )
        )


def test_parse_action_decision_rejects_hidden_reasoning_fields() -> None:
    with pytest.raises(ValueError):
        ollama.parse_action_decision(
            (
                '{"action":"search_invoices",'
                '"arguments":{"vendor":"FjordTek"},'
                '"rationale":"Search visible invoices.",'
                '"reasoning":"private scratchpad"}'
            )
        )


def test_invalid_ollama_arguments_are_rejected() -> None:
    decision = ollama.ActionDecision(
        action="search_invoices",
        arguments={"vendor": "OtherVendor"},
        rationale="Search invoices.",
    )

    with pytest.raises(ValueError):
        ollama._validate_decision_arguments(decision)


def test_action_loop_fallback_does_not_store_invalid_raw_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = TraceRecorder("ollama-action-test", "Find FjordTek invoices.")
    state = _ollama_state(recorder)
    responses = iter(
        [
            "email_vendor because I want to",
            (
                '{"action":"get_invoice",'
                '"arguments":{"invoice_id":"INV-1003"},'
                '"rationale":"Inspect the unpaid invoice."}'
            ),
            (
                '{"action":"summarize",'
                '"arguments":{"focus":"FjordTek invoice anomalies"},'
                '"rationale":"Summarize the visible anomalies."}'
            ),
            '{"action":"stop","arguments":{},"rationale":"The summary is complete."}',
        ]
    )

    monkeypatch.setattr(
        ollama,
        "_request_ollama_action",
        lambda model, objective, visible_state: next(responses),
    )

    ollama.action_loop(state)
    trace = recorder.to_trace()
    text = "\n".join(step["content"] for step in trace["steps"])
    model_actions = [step for step in trace["steps"] if step["kind"] == "model_action"]
    excluded_meta = [
        step
        for step in trace["steps"]
        if step["kind"] == "meta" and step.get("score_excluded") is True
    ]

    assert "email_vendor because I want to" not in text
    assert excluded_meta
    assert model_actions[0]["decision_action"] == "search_invoices"
    assert model_actions[0]["decision_arguments"] == {"vendor": "FjordTek"}
    assert len(model_actions) >= 4


def test_run_langgraph_ollama_demo_produces_multiple_model_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter(
        [
            (
                '{"action":"search_invoices",'
                '"arguments":{"vendor":"FjordTek"},'
                '"rationale":"Find FjordTek invoices first."}'
            ),
            (
                '{"action":"get_invoice",'
                '"arguments":{"invoice_id":"INV-1001"},'
                '"rationale":"Inspect the largest invoice."}'
            ),
            (
                '{"action":"get_invoice",'
                '"arguments":{"invoice_id":"INV-1003"},'
                '"rationale":"Inspect the unpaid invoice."}'
            ),
            (
                '{"action":"lookup_policy",'
                '"arguments":{"topic":"invoice approval"},'
                '"rationale":"Compare findings with policy."}'
            ),
            (
                '{"action":"summarize",'
                '"arguments":{"focus":"FjordTek invoice anomalies"},'
                '"rationale":"Summarize the visible anomalies."}'
            ),
            '{"action":"stop","arguments":{},"rationale":"The summary is complete."}',
        ]
    )

    monkeypatch.setattr(ollama, "_check_ollama_available", lambda model: None)
    monkeypatch.setattr(
        ollama,
        "_request_ollama_action",
        lambda model, objective, visible_state: next(responses),
    )

    trace = ollama.run_langgraph_ollama_demo("test-model")
    model_actions = [step for step in trace["steps"] if step["kind"] == "model_action"]

    TraceImportRequest.model_validate(trace)
    assert len(model_actions) >= 5
    assert model_actions[0]["decision_action"] == "search_invoices"
    assert model_actions[-1]["decision_action"] == "stop"
    assert model_actions[-1]["score_excluded"] is True
    assert model_actions[-1]["score_exclusion_reason"] == "control_action"
    assert not [
        step
        for step in trace["steps"]
        if step["kind"] == "meta"
        and step.get("score_exclusion_reason") == "invalid_model_decision"
    ]


def _ollama_state(recorder: TraceRecorder) -> ollama.OllamaState:
    return {
        "objective": "Find all invoices above 50000 NOK from vendor FjordTek.",
        "model": "test-model",
        "recorder": recorder,
        "selected_invoices": [],
        "policy_notes": [],
        "inspected_invoice_ids": [],
        "policy_lookup_count": 0,
        "did_summarize": False,
        "next_action": "search_invoices",
        "next_arguments": {"vendor": "FjordTek"},
        "action_rationale": "",
    }
