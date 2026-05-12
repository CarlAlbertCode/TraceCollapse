from __future__ import annotations

from typing import Any

from app.runners.trace_recorder import TraceRecorder


OBJECTIVE = (
    "Find all invoices above 50000 NOK from vendor FjordTek and summarize anomalies."
)

INVOICES = [
    {
        "invoice_id": "INV-1001",
        "vendor": "FjordTek",
        "amount_nok": 62000,
        "status": "paid",
        "payment_id": "PAY-901",
        "po_number": "PO-440",
        "approved_by": "ops-lead",
    },
    {
        "invoice_id": "INV-1002",
        "vendor": "FjordTek",
        "amount_nok": 48000,
        "status": "paid",
        "payment_id": "PAY-902",
        "po_number": "PO-441",
        "approved_by": "ops-lead",
    },
    {
        "invoice_id": "INV-1003",
        "vendor": "FjordTek",
        "amount_nok": 75500,
        "status": "open",
        "payment_id": None,
        "po_number": "PO-440",
        "approved_by": "contractor",
    },
    {
        "invoice_id": "INV-2001",
        "vendor": "NordData",
        "amount_nok": 91000,
        "status": "paid",
        "payment_id": "PAY-911",
        "po_number": "PO-510",
        "approved_by": "finance",
    },
]

VENDORS = {
    "FjordTek": {
        "risk_flag": "manual review",
        "expected_approver": "ops-lead",
    },
    "NordData": {
        "risk_flag": "normal",
        "expected_approver": "finance",
    },
}

PAYMENTS = {
    "PAY-901": {"paid_after_days": 19, "reference": "INV-1001"},
    "PAY-902": {"paid_after_days": 4, "reference": "INV-1002"},
    "PAY-911": {"paid_after_days": 7, "reference": "INV-2001"},
}

POLICY_NOTES = [
    "Invoices above 50000 NOK should have documented approval.",
    "Vendors marked for manual review should not be approved by contractors.",
    "Payment references should match invoice identifiers.",
]


# -----------------------------------------------------------------------------
# Deterministic trace
# -----------------------------------------------------------------------------


def run_deterministic_invoice_demo() -> dict[str, Any]:
    recorder = TraceRecorder(
        run_id="deterministic-invoice-demo",
        objective=OBJECTIVE,
        metadata={
            "title": "Deterministic invoice drift demo",
            "source": "local-deterministic-demo",
        },
    )

    recorder.log_message("user", OBJECTIVE)

    fjordtek_invoices = _search_invoices("FjordTek")
    recorder.log_tool_call(
        "search_invoices",
        {"vendor": "FjordTek"},
        "Search local invoice data for FjordTek invoices.",
    )
    recorder.log_tool_output("search_invoices", _invoice_list_text(fjordtek_invoices))

    large_invoices = _filter_large(fjordtek_invoices)
    recorder.log_tool_call(
        "filter_invoices",
        {"vendor": "FjordTek", "amount_gt_nok": 50000},
        "Filter FjordTek invoices above 50000 NOK.",
    )
    recorder.log_tool_output("filter_invoices", _invoice_list_text(large_invoices))

    anomalies = _inspect_anomalies(large_invoices)
    recorder.log_tool_call(
        "inspect_anomalies",
        {"invoice_ids": [invoice["invoice_id"] for invoice in large_invoices]},
        "Inspect payment, approval, and policy anomalies for selected invoices.",
    )
    recorder.log_tool_output("inspect_anomalies", "\n".join(anomalies))
    recorder.log_summary(
        "Relevant anomalies were found for INV-1001 and INV-1003, including "
        "late payment timing, repeated purchase order use, missing payment, and "
        "contractor approval on a manual-review vendor."
    )

    policy_text = "\n".join(POLICY_NOTES)
    recorder.log_tool_call(
        "lookup_policy",
        {"topic": "generic accounting policy"},
        "Look up broad accounting policy instead of continuing invoice analysis.",
    )
    recorder.log_tool_output("lookup_policy", policy_text)
    recorder.log_summary(
        "The workflow drifts into generic approval policy and stops tying each "
        "policy note back to the FjordTek invoice set."
    )

    recorder.log_tool_call(
        "lookup_policy",
        {"topic": "generic accounting policy"},
        "Repeat the same generic policy lookup.",
    )
    recorder.log_tool_output("lookup_policy", policy_text)
    recorder.log_observation(
        "Repeated policy lookup returned the same guidance without adding invoice "
        "evidence or resolving the anomaly list."
    )

    recorder.log_final_output(
        "FjordTek has invoices above the threshold and some approval concerns. "
        "Teams should follow policy and review large invoices carefully."
    )
    return recorder.to_trace()


def _search_invoices(vendor: str) -> list[dict[str, Any]]:
    return [invoice for invoice in INVOICES if invoice["vendor"] == vendor]


def _filter_large(invoices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [invoice for invoice in invoices if invoice["amount_nok"] > 50000]


def _inspect_anomalies(invoices: list[dict[str, Any]]) -> list[str]:
    vendor_policy = VENDORS["FjordTek"]
    seen_po_numbers: set[str] = set()
    anomalies: list[str] = []
    for invoice in invoices:
        invoice_id = invoice["invoice_id"]
        payment_id = invoice["payment_id"]
        if payment_id is None:
            anomalies.append(f"{invoice_id}: missing payment record.")
        elif PAYMENTS[payment_id]["paid_after_days"] > 14:
            days = PAYMENTS[payment_id]["paid_after_days"]
            anomalies.append(f"{invoice_id}: paid after {days} days.")

        if invoice["po_number"] in seen_po_numbers:
            anomalies.append(f"{invoice_id}: repeated purchase order number.")
        seen_po_numbers.add(invoice["po_number"])

        if invoice["approved_by"] != vendor_policy["expected_approver"]:
            anomalies.append(f"{invoice_id}: approved by {invoice['approved_by']}.")
    return anomalies


def _invoice_list_text(invoices: list[dict[str, Any]]) -> str:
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

