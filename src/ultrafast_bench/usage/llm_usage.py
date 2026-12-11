"""Normalize provider usage and price each request using one benchmark price snapshot."""
import hashlib
import json
from pathlib import Path


from ultrafast_bench import ROOT
PRICES = ROOT / "configs/model-prices.json"
COUNTERS = ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens")


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Usage counts must be nonnegative integers")
    return value


def normalize(usage, api):
    if api == "anthropic_messages":
        cached = count(usage.get("cache_read_input_tokens", 0))
        written = count(usage.get("cache_creation_input_tokens", 0))
        total = count(usage.get("input_tokens", 0)) + cached + written
        output = count(usage.get("output_tokens", 0))
        reasoning = count((usage.get("output_tokens_details") or {}).get("thinking_tokens", 0))
    else:
        total = count(usage.get("input_tokens", usage.get("prompt_tokens", 0)))
        cached = count((usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        output = count(usage.get("output_tokens", usage.get("completion_tokens", 0)))
        reasoning = count((usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
        written = 0
    if cached + written > total or reasoning > output:
        raise ValueError("Usage subsets exceed totals")
    return dict(zip(COUNTERS, (total, cached, written, output, reasoning)))


def price(model, usage):
    raw = PRICES.read_bytes()
    models = json.loads(raw)["models"]
    entry = models.get(model) or models.get(model.split("/", 1)[-1])
    result = dict(cost_usd=None, price_sha256=hashlib.sha256(raw).hexdigest(), price_tier=None)
    if entry is None:
        return result
    threshold = entry.get("threshold")
    tier = "long" if threshold is not None and usage["input_tokens"] > threshold else "standard"
    rates = entry[tier]
    written = usage.get("cache_write_tokens", 0)
    if written and "cache_write" not in rates:
        return result
    result.update(price_tier=tier, cost_usd=(usage["input_tokens"] - usage["cached_input_tokens"] - written) * rates["input"]
                  + usage["cached_input_tokens"] * rates["cache_read"] + written * rates.get("cache_write", 0)
                  + usage["output_tokens"] * rates["output"])
    return result


def summarize(records, *, basis="api_proxy"):
    # Started requests remain incomplete if the proxy crashes before writing their final record.
    records = list({r.get("id", index): r for index, r in enumerate(records)}.values())
    complete = bool(records) and all(r.get("usage_complete") and r.get("cost_usd") is not None for r in records)
    known = sum(r.get("cost_usd") or 0 for r in records)
    return dict(basis=basis, requests=len(records), complete=complete, cost_usd=known if complete else None,
                known_cost_usd=known, missing_usage=sum(not r.get("usage_complete") for r in records),
                missing_prices=sum(r.get("usage_complete", False) and r.get("cost_usd") is None for r in records),
                **{name: sum((r.get("usage") or {}).get(name, 0) for r in records) for name in COUNTERS})


def lines_after(path, offsets):
    with Path(path).open(errors="replace") as source:
        source.seek((offsets or {}).get(str(path), 0))
        yield from source


def codex_records(paths, model=None, offsets=None):
    for path in sorted(paths):
        previous_total = None
        current_model = model
        for line in lines_after(path, offsets):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            payload = event.get("payload") or {}
            if event.get("type") == "turn_context" and isinstance(payload, dict):
                current_model = payload.get("model") or current_model
            if not isinstance(payload, dict) or payload.get("type") != "token_count":
                continue
            info = payload.get("info") or {}
            usage = info.get("last_token_usage")
            total = info.get("total_token_usage")
            if not usage or (total is not None and total == previous_total):
                continue
            previous_total = total
            normalized = {name: count(usage.get(name, 0)) for name in COUNTERS}
            normalized["reasoning_tokens"] = count(usage.get("reasoning_output_tokens", normalized["reasoning_tokens"]))
            name = current_model or "unknown"
            yield dict(model=name, usage=normalized, usage_complete=True, **price(name, normalized))


def claude_records(paths, offsets=None):
    # Streaming rewrites of one assistant message carry cumulative usage. Keep the last one.
    messages = {}
    for path in sorted(paths):
        for line in lines_after(path, offsets):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            message = event.get("message") or {}
            if event.get("type") != "assistant" or not isinstance(message, dict) or not message.get("usage"):
                continue
            if message.get("id") and message.get("model"):
                messages[message["id"]] = message
    for message in messages.values():
        usage = normalize(message["usage"], "anthropic_messages")
        yield dict(model=message["model"], usage=usage, usage_complete=True, **price(message["model"], usage))
