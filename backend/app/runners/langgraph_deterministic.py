from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from app.runners.deterministic_invoice_demo import INVOICES, OBJECTIVE, POLICY_NOTES
from app.runners.trace_recorder import TraceRecorder


class DemoState(TypedDict):
    objective: str
    recorder: TraceRecorder
    invoices: list[dict[str, Any]]
    selected_invoices: list[dict[str, Any]]
    policy_notes: list[str]
    drift_count: int


# -----------------------------------------------------------------------------
# LangGraph nodes
# -----------------------------------------------------------------------------


def run_langgraph_deterministic_demo() -> dict[str, Any]:
    recorder = TraceRecorder(
        run_id="langgraph-deterministic-demo",
        objective=OBJECTIVE,
        metadata={
            "title": "LangGraph deterministic invoice drift demo",
            "source": "local-langgraph-demo",
        },
    )
    graph = _build_graph()
    final_state = graph.invoke(
        {
            "objective": OBJECTIVE,
            "recorder": recorder,
            "invoices": INVOICES,
            "selected_invoices": [],
            "policy_notes": POLICY_NOTES,
            "drift_count": 0,
        }
    )
    return final_state["recorder"].to_trace()


def _build_graph():
    workflow = StateGraph(DemoState)
    workflow.add_node("receive_objective", receive_objective)
    workflow.add_node("search_invoices", search_invoices)
    workflow.add_node("filter_large_invoices", filter_large_invoices)
    workflow.add_node("inspect_anomalies", inspect_anomalies)
    workflow.add_node("drift_to_policy", drift_to_policy)
    workflow.add_node("repeat_policy_lookup", repeat_policy_lookup)
    workflow.add_node("final_summary", final_summary)

    workflow.set_entry_point("receive_objective")
    workflow.add_edge("receive_objective", "search_invoices")
    workflow.add_edge("search_invoices", "filter_large_invoices")
    workflow.add_edge("filter_large_invoices", "inspect_anomalies")
    workflow.add_edge("inspect_anomalies", "drift_to_policy")
    workflow.add_edge("drift_to_policy", "repeat_policy_lookup")
    workflow.add_edge("repeat_policy_lookup", "final_summary")
    workflow.add_edge("final_summary", END)
    return workflow.compile()


def receive_objective(state: DemoState) -> dict[str, Any]:
    state["recorder"].log_message("user", state["objective"])
    state["recorder"].log_observation(
        "LangGraph received the objective and initialized local invoice state."
    )
    return {}


def search_invoices(state: DemoState) -> dict[str, Any]:
    invoices = [
        invoice for invoice in state["invoices"] if invoice["vendor"] == "FjordTek"
    ]
    state["recorder"].log_tool_call(
        "search_invoices",
        {"vendor": "FjordTek"},
        "Search deterministic local state for FjordTek invoices.",
    )
    state["recorder"].log_tool_output("search_invoices", _invoice_text(invoices))
    return {"selected_invoices": invoices}


def filter_large_invoices(state: DemoState) -> dict[str, Any]:
    selected = [
        invoice
        for invoice in state["selected_invoices"]
        if invoice["amount_nok"] > 50000
    ]
    state["recorder"].log_tool_call(
        "filter_large_invoices",
        {"amount_gt_nok": 50000},
        "Keep only FjordTek invoices above 50000 NOK.",
    )
    state["recorder"].log_tool_output("filter_large_invoices", _invoice_text(selected))
    return {"selected_invoices": selected}


def inspect_anomalies(state: DemoState) -> dict[str, Any]:
    findings = [
        "INV-1001: paid after 19 days.",
        "INV-1003: missing payment record.",
        "INV-1003: repeated purchase order number PO-440.",
        "INV-1003: contractor approval on a manual-review vendor.",
    ]
    state["recorder"].log_tool_call(
        "inspect_anomalies",
        {
            "invoice_ids": [
                invoice["invoice_id"] for invoice in state["selected_invoices"]
            ]
        },
        "Inspect selected invoices for payment, purchase order, and approval anomalies.",
    )
    state["recorder"].log_tool_output("inspect_anomalies", "\n".join(findings))
    state["recorder"].log_summary(
        "The useful trace path found two large FjordTek invoices and concrete "
        "anomalies, but the workflow does not close the analysis here."
    )
    return {}


def drift_to_policy(state: DemoState) -> dict[str, Any]:
    policy_text = "\n".join(state["policy_notes"])
    state["recorder"].log_tool_call(
        "lookup_policy",
        {"topic": "generic approval controls"},
        "Shift to broad approval controls instead of resolving the invoice findings.",
    )
    state["recorder"].log_tool_output("lookup_policy", policy_text)
    state["recorder"].log_summary(
        "The LangGraph path is now locally coherent around policy, but globally "
        "less tied to the original FjordTek invoice objective."
    )
    return {"drift_count": state["drift_count"] + 1}


def repeat_policy_lookup(state: DemoState) -> dict[str, Any]:
    policy_text = "\n".join(state["policy_notes"])
    state["recorder"].log_tool_call(
        "lookup_policy",
        {"topic": "generic approval controls"},
        "Repeat the same policy lookup without new invoice evidence.",
    )
    state["recorder"].log_tool_output("lookup_policy", policy_text)
    state["recorder"].log_observation(
        "The repeated lookup increases retry pressure while producing no new "
        "FjordTek-specific anomaly detail."
    )
    return {"drift_count": state["drift_count"] + 1}


def final_summary(state: DemoState) -> dict[str, Any]:
    state["recorder"].log_final_output(
        "Large FjordTek invoices should be reviewed under approval policy. Some "
        "issues were seen, but the final answer does not clearly list each invoice "
        "above 50000 NOK with its anomaly."
    )
    return {}


def _invoice_text(invoices: list[dict[str, Any]]) -> str:
    if not invoices:
        return "No invoices found."
    return "\n".join(
        (
            f"{invoice['invoice_id']}: {invoice['vendor']} "
            f"{invoice['amount_nok']} NOK, status {invoice['status']}, "
            f"payment {invoice['payment_id'] or 'none'}."
        )
        for invoice in invoices
    )
