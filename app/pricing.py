"""Model token pricing table and cost estimation helpers.

NOTE: Rates are estimated standard paid-tier USD per 1M tokens (text, prompts <= 200k).
Actual invoices vary with free-tier quotas, caching, batch discounts, and vendor updates.
Override rates anytime via MODEL_PRICING_JSON in .env.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelRate:
    input_per_1m: float
    output_per_1m: float


# Standard paid-tier estimates (USD per 1M tokens) as of 2026 reference docs.
DEFAULT_PRICING: dict[str, ModelRate] = {
    "gemini-2.5-flash-lite": ModelRate(input_per_1m=0.10, output_per_1m=0.40),
    "gemini-2.5-flash-lite-preview-06-17": ModelRate(input_per_1m=0.10, output_per_1m=0.40),
    "gemini-2.5-flash": ModelRate(input_per_1m=0.30, output_per_1m=2.50),
    "gemini-2.5-pro": ModelRate(input_per_1m=1.25, output_per_1m=10.00),
    "gemini-2.0-flash-lite": ModelRate(input_per_1m=0.075, output_per_1m=0.30),
    "gemini-2.0-flash": ModelRate(input_per_1m=0.10, output_per_1m=0.40),
    "gemini-1.5-flash": ModelRate(input_per_1m=0.075, output_per_1m=0.30),
    "gemini-1.5-pro": ModelRate(input_per_1m=1.25, output_per_1m=5.00),
    # Gemini 3.x family (standard paid-tier estimates per 1M tokens; override via MODEL_PRICING_JSON)
    "gemini-3.1-flash-lite": ModelRate(input_per_1m=0.25, output_per_1m=1.50),
    "gemini-3-flash-preview": ModelRate(input_per_1m=0.50, output_per_1m=3.00),
    "gemini-3-flash": ModelRate(input_per_1m=0.50, output_per_1m=3.00),
    "gemini-3.5-flash-lite": ModelRate(input_per_1m=0.30, output_per_1m=2.50),
    "gemini-3.5-flash": ModelRate(input_per_1m=1.50, output_per_1m=9.00),
    "gemini-3.8-flash": ModelRate(input_per_1m=0.75, output_per_1m=3.75),
    "gemini-3.1-pro": ModelRate(input_per_1m=2.00, output_per_1m=12.00),
    # Mock models used ONLY in tests / clearly labelled mock evaluation runs
    "mock-cheap": ModelRate(input_per_1m=0.10, output_per_1m=0.40),
    "mock-strong": ModelRate(input_per_1m=0.30, output_per_1m=2.50),
    "mock-backup": ModelRate(input_per_1m=1.25, output_per_1m=10.00),
}

# Conservative fallback rate when an unknown model name is configured without overrides.
FALLBACK_UNKNOWN_RATE = ModelRate(input_per_1m=0.30, output_per_1m=2.50)


class PricingTable:
    """Lookup token rates and estimate USD request costs."""

    def __init__(self, overrides: dict[str, dict[str, float]] | None = None) -> None:
        self._rates: dict[str, ModelRate] = dict(DEFAULT_PRICING)
        if overrides:
            for model, spec in overrides.items():
                self._rates[model.lower()] = ModelRate(
                    input_per_1m=float(spec["input"]),
                    output_per_1m=float(spec["output"]),
                )

    def get_rate(self, model: str) -> ModelRate:
        key = model.lower().removeprefix("models/")
        if key in self._rates:
            return self._rates[key]
        # Prefix match handles dated/pinned suffixes like gemini-2.5-flash-001
        for known_name, rate in sorted(self._rates.items(), key=lambda kv: -len(kv[0])):
            if key.startswith(known_name):
                return rate
        return FALLBACK_UNKNOWN_RATE

    def estimate_cost_usd(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        thinking_tokens: int = 0,
    ) -> float:
        rate = self.get_rate(model)
        billable_output = max(0, completion_tokens) + max(0, thinking_tokens)
        billable_input = max(0, prompt_tokens)
        cost = (billable_input * rate.input_per_1m + billable_output * rate.output_per_1m) / 1_000_000.0
        return round(cost, 8)
