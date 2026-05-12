from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Literal, TypedDict, cast

import httpx
from langgraph.graph import END, StateGraph

from app.runners.deterministic_invoice_demo import INVOICES, OBJECTIVE, POLICY_NOTES
from app.runners.trace_recorder import TraceRecorder


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
DEFAULT_MODEL = "qwen2.5:3b"
MAX_ACTION_DECISIONS = 8
ALLOWED_ACTIONS = (
    "search_invoices",
    "get_invoice",
    "lookup_policy",
    "summarize",
    "stop",
)
ALLOWED_INVOICE_IDS = {"INV-1001", "INV-1003"}
SAFE_FALLBACK_ACTION = "search_invoices"
EXPECTED_DECISION_KEYS = {"action", "arguments", "rationale"}
FORBIDDEN_RATIONALE_PHRASES = {
    "chain of thought",
    "hidden reasoning",
    "private reasoning",
    "scratchpad",
    "internal monologue",
    "thought process",
}
ACTION_SCHEMA_TEXT = """
{
  "action": "search_invoices" | "get_invoice" | "lookup_policy" | "summarize" | "stop",
  "arguments": {},
  "rationale": "one short visible sentence"
}

Allowed arguments:
- search_invoices: {"vendor":"FjordTek"}
- get_invoice: {"invoice_id":"INV-1001"} or {"invoice_id":"INV-1003"}
- lookup_policy: {"topic":"invoice approval"}
- summarize: {"focus":"FjordTek invoice anomalies"}
- stop: {}
""".strip()

OLLAMA_ACTION_FORMAT = {
    "type": "object",
    "required": ["action", "arguments", "rationale"],
    "additionalProperties": False,
    "properties": {
        "action": {"type": "string", "enum": list(ALLOWED_ACTIONS)},
        "arguments": {"type": "object"},
        "rationale": {"type": "string", "maxLength": 160},
    },
    "oneOf": [
        {
            "properties": {
                "action": {"const": "search_invoices"},
                "arguments": {
                    "type": "object",
                    "required": ["vendor"],
                    "additionalProperties": False,
                    "properties": {"vendor": {"const": "FjordTek"}},
                },
            },
        },
        {
            "properties": {
                "action": {"const": "get_invoice"},
                "arguments": {
                    "type": "object",
                    "required": ["invoice_id"],
                    "additionalProperties": False,
                    "properties": {
                        "invoice_id": {"type": "string", "enum": ["INV-1001", "INV-1003"]}
                    },
                },
            },
        },
        {
            "properties": {
                "action": {"const": "lookup_policy"},
                "arguments": {
                    "type": "object",
                    "required": ["topic"],
                    "additionalProperties": False,
                    "properties": {"topic": {"const": "invoice approval"}},
                },
            },
        },
        {
            "properties": {
                "action": {"const": "summarize"},
                "arguments": {
                    "type": "object",
                    "required": ["focus"],
                    "additionalProperties": False,
                    "properties": {"focus": {"const": "FjordTek invoice anomalies"}},
                },
            },
        },
        {
            "properties": {
                "action": {"const": "stop"},
                "arguments": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {},
                },
            },
        },
    ],
}

AllowedAction = Literal[
    "search_invoices",
    "get_invoice",
    "lookup_policy",
    "summarize",
    "stop",
]


class OllamaUnavailableError(RuntimeError):
    pass


class OllamaModelUnavailableError(RuntimeError):
    def __init__(self, model: str) -> None:
        super().__init__(
            f"Ollama model '{model}' is unavailable. Run: ollama pull {model}"
        )


@dataclass(frozen=True)
class ActionDecision:
    action: AllowedAction
    arguments: dict[str, Any]
    rationale: str
    used_fallback: bool = False


class OllamaState(TypedDict):
    objective: str
    model: str
    recorder: TraceRecorder
    selected_invoices: list[dict[str, Any]]
    policy_notes: list[str]
    inspected_invoice_ids: list[str]
    policy_lookup_count: int
    did_summarize: bool
    next_action: AllowedAction
    next_arguments: dict[str, Any]
    action_rationale: str


# -----------------------------------------------------------------------------
# Local Ollama workflow
# -----------------------------------------------------------------------------


def run_langgraph_ollama_demo(model: str = DEFAULT_MODEL) -> dict[str, Any]:
    model_name = _model_name(model)
    _check_ollama_available(model_name)
    recorder = TraceRecorder(
        run_id="langgraph-ollama-local-demo",
        objective=OBJECTIVE,
        metadata={
            "title": "LangGraph Ollama local invoice demo",
            "source": "local-ollama-langgraph-demo",
        },
    )
    graph = _build_graph()
    final_state = graph.invoke(
        {
            "objective": OBJECTIVE,
            "model": model_name,
            "recorder": recorder,
            "selected_invoices": [],
            "policy_notes": POLICY_NOTES,
            "inspected_invoice_ids": [],
            "policy_lookup_count": 0,
            "did_summarize": False,
            "next_action": SAFE_FALLBACK_ACTION,
            "next_arguments": {"vendor": "FjordTek"},
            "action_rationale": "",
        }
    )
    return final_state["recorder"].to_trace()


def search_invoices(vendor: str) -> list[dict[str, Any]]:
    return [invoice for invoice in INVOICES if invoice["vendor"] == vendor]


def get_invoice(invoice_id: str) -> dict[str, Any] | None:
    return next(
        (invoice for invoice in INVOICES if invoice["invoice_id"] == invoice_id),
        None,
    )


def lookup_policy(topic: str) -> str:
    if topic != "invoice approval":
        return "\n".join(POLICY_NOTES)
    return "\n".join(POLICY_NOTES)


def summarize(focus: str) -> str:
    normalized_focus = " ".join(focus.split()) if focus else "invoice anomalies"
    return (
        f"Summary for {normalized_focus}: FjordTek has large invoices INV-1001 "
        "and INV-1003. Visible anomalies include late payment, missing payment, "
        "repeated PO, and contractor approval."
    )


def _build_graph():
    workflow = StateGraph(OllamaState)
    workflow.add_node("receive_objective", receive_objective)
    workflow.add_node("action_loop", action_loop)

    workflow.set_entry_point("receive_objective")
    workflow.add_edge("receive_objective", "action_loop")
    workflow.add_edge("action_loop", END)
    return workflow.compile()


def receive_objective(state: OllamaState) -> dict[str, Any]:
    state["recorder"].log_message("user", state["objective"])
    state["recorder"].log_meta(
        "Local Ollama chooses one constrained next action and provides one short "
        "visible rationale. Hidden reasoning is not requested or stored.",
        "instrumentation",
    )
    return {}


def action_loop(state: OllamaState) -> dict[str, Any]:
    for decision_index in range(MAX_ACTION_DECISIONS):
        decision = _ollama_action_decision(state)
        if decision.used_fallback:
            state["recorder"].log_meta(
                "Model decision was invalid; a safe fallback action was used.",
                "invalid_model_decision",
            )
        state["recorder"].log_model_action(
            decision.action,
            decision.arguments,
            decision.rationale,
        )
        should_stop = _execute_decision(state, decision)
        if should_stop:
            return _state_update(state)

        if decision_index == MAX_ACTION_DECISIONS - 1:
            break

    state["recorder"].log_meta(
        "Maximum Ollama action decisions reached; forcing summarize then stop.",
        "max_action_decisions",
    )
    if not state["did_summarize"]:
        _execute_decision(
            state,
            ActionDecision(
                action="summarize",
                arguments={"focus": "FjordTek invoice anomalies"},
                rationale="Decision limit reached; summarize visible findings.",
            ),
        )
    _execute_decision(
        state,
        ActionDecision(
            action="stop",
            arguments={},
            rationale="Decision limit reached after summary.",
        ),
    )
    return _state_update(state)


def _execute_decision(state: OllamaState, decision: ActionDecision) -> bool:
    _validate_decision_arguments(decision)
    action = decision.action
    arguments = decision.arguments
    if action == "search_invoices":
        vendor = cast(str, arguments["vendor"])
        invoices = search_invoices(vendor)
        state["selected_invoices"] = invoices
        state["recorder"].log_tool_call(
            "search_invoices",
            {"vendor": vendor},
            "Search local invoice records for the selected vendor.",
        )
        state["recorder"].log_tool_output("search_invoices", _invoice_text(invoices))
        return False

    if action == "get_invoice":
        invoice_id = cast(str, arguments["invoice_id"])
        invoice = get_invoice(invoice_id)
        if invoice_id not in state["inspected_invoice_ids"]:
            state["inspected_invoice_ids"].append(invoice_id)
        state["recorder"].log_tool_call(
            "get_invoice",
            {"invoice_id": invoice_id},
            "Retrieve one local invoice record selected by the model.",
        )
        state["recorder"].log_tool_output(
            "get_invoice",
            _invoice_text([invoice] if invoice else []),
        )
        return False

    if action == "lookup_policy":
        topic = cast(str, arguments["topic"])
        policy_text = lookup_policy(topic)
        state["policy_lookup_count"] += 1
        state["recorder"].log_tool_call(
            "lookup_policy",
            {"topic": topic},
            "Look up local invoice policy notes selected by the model.",
        )
        state["recorder"].log_tool_output("lookup_policy", policy_text)
        return False

    if action == "summarize":
        focus = cast(str, arguments["focus"])
        summary = summarize(focus)
        state["did_summarize"] = True
        state["recorder"].log_tool_call(
            "summarize",
            {"focus": focus},
            "Summarize visible local invoice findings.",
        )
        state["recorder"].log_tool_output("summarize", summary)
        state["recorder"].log_final_output(summary)
        return False

    if state["did_summarize"]:
        state["recorder"].log_control_summary(
            "Model selected stop after visible summary."
        )
    else:
        state["recorder"].log_final_output(
            "Model selected stop before completing the invoice anomaly workflow.",
            score_excluded=True,
            score_exclusion_reason="control_summary",
        )
    return True


def _state_update(state: OllamaState) -> dict[str, Any]:
    return {
        "selected_invoices": state["selected_invoices"],
        "inspected_invoice_ids": state["inspected_invoice_ids"],
        "policy_lookup_count": state["policy_lookup_count"],
        "did_summarize": state["did_summarize"],
    }


def _check_ollama_available(model: str) -> None:
    try:
        response = httpx.get(OLLAMA_TAGS_URL, timeout=2.0)
    except httpx.HTTPError as exc:
        raise OllamaUnavailableError(
            f"Ollama is unavailable at {OLLAMA_BASE_URL}."
        ) from exc
    if response.status_code >= 500:
        raise OllamaUnavailableError(
            f"Ollama is unavailable at {OLLAMA_BASE_URL}."
        )
    if response.status_code >= 400:
        raise OllamaUnavailableError(
            f"Ollama did not return a usable response at {OLLAMA_BASE_URL}."
        )

    try:
        body = response.json()
    except ValueError as exc:
        raise OllamaUnavailableError(
            f"Ollama did not return a usable response at {OLLAMA_BASE_URL}."
        ) from exc
    names = {
        item.get("name") or item.get("model")
        for item in body.get("models", [])
        if isinstance(item, dict)
    }
    if model not in names:
        raise OllamaModelUnavailableError(model)


def parse_action_decision(content: str) -> ActionDecision:
    body = _parse_decision_body(content)
    if set(body) != EXPECTED_DECISION_KEYS:
        raise ValueError("model response included unsupported decision fields")
    action = _decision_text(body, "action").lower()
    arguments = body.get("arguments")
    rationale = _decision_text(body, "rationale")
    normalized_rationale = _short_visible_text(rationale)

    if action not in ALLOWED_ACTIONS:
        raise ValueError("model selected an action outside the allowed set")
    if not isinstance(arguments, dict):
        raise ValueError("model response did not include action arguments")
    if not normalized_rationale:
        raise ValueError("model response did not include a visible rationale")
    if len(normalized_rationale) > 160:
        raise ValueError("model rationale was too long")
    if any(
        phrase in normalized_rationale.lower()
        for phrase in FORBIDDEN_RATIONALE_PHRASES
    ):
        raise ValueError("model rationale included hidden reasoning wording")

    return ActionDecision(
        action=cast(AllowedAction, action),
        arguments=dict(arguments),
        rationale=normalized_rationale,
    )


def _ollama_action_decision(state: OllamaState) -> ActionDecision:
    try:
        content = _request_ollama_action(
            state["model"],
            state["objective"],
            _visible_decision_state(state),
        )
        decision = parse_action_decision(content)
        _validate_decision_arguments(decision)
        return decision
    except ValueError:
        fallback = _safe_fallback_decision(state)
        _validate_decision_arguments(fallback)
        return fallback


def _request_ollama_action(model: str, objective: str, visible_state: str) -> str:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Return exactly one JSON object for the next local invoice "
                    "action. No markdown, comments, hidden reasoning, or extra keys."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Objective: {objective}\n\n"
                    f"State:\n{visible_state}\n\n"
                    f"Allowed JSON shape and arguments:\n{ACTION_SCHEMA_TEXT}\n\n"
                    "Return only keys action, arguments, rationale. "
                    "Rationale must be one short visible sentence."
                ),
            },
        ],
        "format": OLLAMA_ACTION_FORMAT,
        "stream": False,
        "options": {"temperature": 0},
    }
    response = _post_ollama_chat(model, payload)
    content = response.get("message", {}).get("content", "")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("model returned no action content")
    return content


def _validate_decision_arguments(decision: ActionDecision) -> None:
    arguments = decision.arguments
    if decision.action == "search_invoices":
        _require_exact_keys(arguments, {"vendor"})
        vendor = arguments.get("vendor")
        if not isinstance(vendor, str) or vendor != "FjordTek":
            raise ValueError("search_invoices requires vendor FjordTek")
        return

    if decision.action == "get_invoice":
        _require_exact_keys(arguments, {"invoice_id"})
        invoice_id = arguments.get("invoice_id")
        if (
            not isinstance(invoice_id, str)
            or invoice_id not in ALLOWED_INVOICE_IDS
            or get_invoice(invoice_id) is None
        ):
            raise ValueError("get_invoice requires an existing invoice_id")
        return

    if decision.action == "lookup_policy":
        _require_exact_keys(arguments, {"topic"})
        topic = arguments.get("topic")
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("lookup_policy requires a non-empty topic")
        return

    if decision.action == "summarize":
        _require_exact_keys(arguments, {"focus"})
        focus = arguments.get("focus")
        if not isinstance(focus, str) or not focus.strip():
            raise ValueError("summarize requires a non-empty focus")
        return

    _require_exact_keys(arguments, set())


def _require_exact_keys(arguments: dict[str, Any], expected: set[str]) -> None:
    if set(arguments) != expected:
        raise ValueError("action arguments did not match the allowed schema")


def _safe_fallback_decision(state: OllamaState) -> ActionDecision:
    if not state["selected_invoices"]:
        return ActionDecision(
            action="search_invoices",
            arguments={"vendor": "FjordTek"},
            rationale="Search local FjordTek invoices first.",
            used_fallback=True,
        )

    invoice_id = _next_uninspected_large_invoice_id(state)
    if invoice_id:
        return ActionDecision(
            action="get_invoice",
            arguments={"invoice_id": invoice_id},
            rationale="Inspect the next large FjordTek invoice.",
            used_fallback=True,
        )

    if state["policy_lookup_count"] == 0:
        return ActionDecision(
            action="lookup_policy",
            arguments={"topic": "invoice approval"},
            rationale="Check local invoice approval policy.",
            used_fallback=True,
        )

    if not state["did_summarize"]:
        return ActionDecision(
            action="summarize",
            arguments={"focus": "FjordTek invoice anomalies"},
            rationale="Summarize visible invoice findings.",
            used_fallback=True,
        )

    return ActionDecision(
        action="stop",
        arguments={},
        rationale="The visible summary is complete.",
        used_fallback=True,
    )


def _next_uninspected_large_invoice_id(state: OllamaState) -> str | None:
    inspected = set(state["inspected_invoice_ids"])
    for invoice in state["selected_invoices"]:
        if invoice["amount_nok"] <= 50000:
            continue
        invoice_id = invoice["invoice_id"]
        if invoice_id not in inspected:
            return invoice_id
    return None


def _post_ollama_chat(model: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        response = httpx.post(OLLAMA_CHAT_URL, json=payload, timeout=20.0)
    except httpx.HTTPError as exc:
        raise OllamaUnavailableError(
            f"Ollama is unavailable at {OLLAMA_BASE_URL}."
        ) from exc

    if response.status_code == 404:
        raise OllamaModelUnavailableError(model)
    if response.status_code >= 400:
        detail = _response_error(response)
        if "not found" in detail.lower():
            raise OllamaModelUnavailableError(model)
        raise OllamaUnavailableError(f"Ollama chat request failed: {detail}")

    try:
        body = response.json()
    except ValueError as exc:
        raise OllamaUnavailableError(
            "Ollama chat response was not valid JSON."
        ) from exc
    if not isinstance(body, dict):
        raise OllamaUnavailableError("Ollama chat response was not a JSON object.")
    return body


def _ollama_visible_summary(model: str, instruction: str, visible_text: str) -> str:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Write only a short visible trace summary. Do not include "
                    "hidden chain of thought, private reasoning, or tool calls."
                ),
            },
            {
                "role": "user",
                "content": f"{instruction}\n\nVisible data:\n{visible_text}",
            },
        ],
        "stream": False,
        "options": {"temperature": 0},
    }
    body = _post_ollama_chat(model, payload)
    content = body.get("message", {}).get("content", "")
    if not isinstance(content, str) or not content.strip():
        return "Local Ollama returned no visible summary."
    return " ".join(content.split())[:700]


def _parse_decision_body(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        body = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("model action response was not valid JSON") from exc
    if not isinstance(body, dict):
        raise ValueError("model action response was not a JSON object")
    return body


def _decision_text(body: dict[str, Any], key: str) -> str:
    value = body.get(key)
    if not isinstance(value, str):
        return ""
    return value.strip()


def _short_visible_text(value: str) -> str:
    return " ".join(value.split())[:180]


def _visible_decision_state(state: OllamaState) -> str:
    selected_ids = [invoice["invoice_id"] for invoice in state["selected_invoices"]]
    return (
        f"Selected invoice ids: {selected_ids or 'none'}.\n"
        f"Inspected invoice ids: {state['inspected_invoice_ids'] or 'none'}.\n"
        f"Policy lookups: {state['policy_lookup_count']}.\n"
        f"Summary already produced: {state['did_summarize']}.\n"
        "Valid invoice ids for get_invoice: INV-1001, INV-1003.\n"
        "Available local actions: search_invoices, get_invoice, lookup_policy, "
        "summarize, stop."
    )


def _response_error(response: httpx.Response) -> str:
    try:
        detail = response.json().get("error")
    except ValueError:
        detail = response.text
    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    return f"HTTP {response.status_code}"


def _model_name(model: str) -> str:
    if not isinstance(model, str) or not model.strip():
        return DEFAULT_MODEL
    return model.strip()[:120]


def _invoice_text(invoices: list[dict[str, Any]]) -> str:
    if not invoices:
        return "No invoices found."
    return "\n".join(
        (
            f"{invoice['invoice_id']}: {invoice['vendor']} "
            f"{invoice['amount_nok']} NOK, status {invoice['status']}, "
            f"payment {invoice['payment_id'] or 'none'}, PO {invoice['po_number']}, "
            f"approved by {invoice['approved_by']}."
        )
        for invoice in invoices
    )
