"""Price normalized, deduplicated API calls and populate Harbor's native result fields.

Input/output totals include cache/reasoning respectively. Native adapters own wire
normalization; this module owns accounting. Unknown prices stay unknown, never zero.
"""
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from harbor.models.agent.context import AgentContext, ModelUsage


def usage_report(records: list[dict], price_file: Path, *, coverage: dict) -> dict:
    raw_prices = price_file.read_bytes()
    pricing = json.loads(raw_prices)
    unique = {}
    for row in records:
        if row["id"] in unique and unique[row["id"]] != row:
            raise ValueError(f"Conflicting usage for {row['id']}")
        unique[row["id"]] = row
        for key in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens"):
            if type(row[key]) is not int or row[key] < 0:
                raise ValueError(f"Invalid {key} for {row['id']}")
        if row["cache_read_tokens"] + row["cache_write_tokens"] > row["input_tokens"]:
            raise ValueError("Cache tokens exceed total input")
        if row["reasoning_tokens"] > row["output_tokens"]:
            raise ValueError("Reasoning tokens exceed total output")
    groups = defaultdict(list)
    calls = []
    for row in unique.values():
        row = dict(row)
        rate = pricing["models"].get(pricing.get("model_aliases", {}).get(row["model"], row["model"]))
        amounts = {"input": row["input_tokens"] - row["cache_read_tokens"] - row["cache_write_tokens"],
                   "cache_read": row["cache_read_tokens"], "output": row["output_tokens"]}
        row["api_equivalent_usd"] = row["api_equivalent_cny"] = row["estimated_plan_credits"] = None
        if rate and not row["cache_write_tokens"]:
            for currency in ("usd", "cny"):
                if rate.get(f"{currency}_per_million"):
                    row[f"api_equivalent_{currency}"] = str(sum(
                        Decimal(n) * Decimal(rate[f"{currency}_per_million"][k])
                        for k, n in amounts.items()) / 1_000_000)
            if row.get("timestamp_ms") is not None:
                off_peak = pricing["credits_off_peak"]
                local = datetime.fromtimestamp(row["timestamp_ms"] / 1000, ZoneInfo(off_peak["timezone"]))
                in_window = (local.weekday() in off_peak.get("weekdays", range(7))
                             and off_peak["start_hour"] <= local.hour < off_peak["end_hour"])
                discounted = not in_window if off_peak.get("outside_window") else in_window
                factor = Decimal(off_peak["factor"] if discounted else "1")
                promotion = rate.get("credits_promotion")
                if promotion and promotion["start_date"] <= local.date().isoformat() <= promotion["end_date"]:
                    factor *= Decimal(promotion["factor"])
                row["estimated_plan_credits"] = str(factor * sum(
                    Decimal(n) * Decimal(rate["credits_per_token"][k]) for k, n in amounts.items()))
                row["credits_factor"] = str(factor)
        groups[row["model"]].append(row)
        calls.append(row)

    def totals(rows):
        result = {key: sum(r[key] for r in rows) for key in
                  ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens")}
        for key in ("api_equivalent_usd", "api_equivalent_cny", "estimated_plan_credits"):
            known = [Decimal(r[key]) for r in rows if r[key] is not None]
            result[key] = str(sum(known, Decimal(0))) if rows and len(known) == len(rows) else None
            result["known_" + key] = str(sum(known, Decimal(0))) if known else None
        result["calls"] = len(rows)
        return result

    return {"schema_version": 1, "basis": "api_list_price_equivalent_not_subscription_cash",
            "pricing": pricing, "pricing_sha256": hashlib.sha256(raw_prices).hexdigest(),
            "coverage": coverage, "credits_time_basis": (
                "proxy request-start timestamp" if coverage.get("source", "").startswith("host_proxy_")
                else "native step-finish timestamp") + "; estimate, not provider bill",
            "totals": totals(calls), "models": {m: totals(rs) for m, rs in groups.items()}, "calls": calls}


def populate_usage(context: AgentContext, report: dict) -> None:
    totals = report["totals"]
    partial = bool(report["coverage"].get("requests_without_usage") or report["coverage"].get("observer_errors"))
    if totals["calls"]:
        context.n_input_tokens = totals["input_tokens"]
        context.n_cache_tokens = totals["cache_read_tokens"]
        context.n_output_tokens = totals["output_tokens"]
        value = totals["api_equivalent_usd"]
        context.cost_usd = float(value) if value is not None and not partial else None
        context.model_usage = {model: ModelUsage(
            n_input_tokens=t["input_tokens"], n_cache_tokens=t["cache_read_tokens"],
            n_output_tokens=t["output_tokens"],
            cost_usd=float(t["api_equivalent_usd"]) if t["api_equivalent_usd"] is not None and not partial else None,
        ) for model, t in report["models"].items()}
    context.metadata = {**(context.metadata or {}), "accounting": {
        "status": "partial" if partial
                  else "observed" if totals["calls"] else "unavailable",
        "artifact": "usage.json", "basis": report["basis"], "coverage": report["coverage"],
        "pricing_sha256": report["pricing_sha256"], "api_equivalent_cny": totals["api_equivalent_cny"],
        "estimated_plan_credits": totals["estimated_plan_credits"],
        "known_api_equivalent_usd": totals["known_api_equivalent_usd"],
        "reasoning_tokens": totals["reasoning_tokens"], "unpriced_models": [
            m for m, t in report["models"].items() if t["api_equivalent_usd"] is None]}}
