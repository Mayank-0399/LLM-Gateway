import re
from dataclasses import dataclass

from gateway.config import ProviderSettings
from gateway.providers.base import Provider
from gateway.schemas import ChatCompletionRequest


@dataclass(frozen=True)
class RouteDecision:
    provider: Provider
    policy: str
    reason: str


def choose_provider(
    request: ChatCompletionRequest,
    providers: list[Provider],
    settings: list[ProviderSettings],
    learned_router=None,
    cheap_probability_threshold: float = 0.65,
) -> RouteDecision:
    for provider in providers:
        if request.model in {provider.model, provider.name}:
            return RouteDecision(provider, "requested-model", "client selected a configured model")

    user_message = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
    prompt = user_message if isinstance(user_message, str) else str(user_message)
    if learned_router is not None:
        probability = learned_router.cheap_probability(prompt)
        desired_role = "cheap" if probability >= cheap_probability_threshold else "strong"
        selected = next(
            ((provider, spec) for provider, spec in zip(providers, settings) if spec.role == desired_role),
            (providers[0], settings[0]),
        )
        return RouteDecision(
            selected[0], f"learned-{desired_role}",
            f"cheap-sufficient probability {probability:.3f}",
        )
    complex_request = (
        len(prompt) > 1200
        or len(prompt.splitlines()) > 30
        or bool(re.search(r"\b(prove|derive|debug|architecture|compare|analyze|multi-step)\b", prompt, re.IGNORECASE))
        or "```" in prompt
    )
    desired_role = "strong" if complex_request else "cheap"
    selected = next(
        ((provider, spec) for provider, spec in zip(providers, settings) if spec.role == desired_role),
        (providers[0], settings[0]),
    )
    return RouteDecision(
        selected[0], f"rules-{desired_role}",
        "complexity rules matched" if complex_request else "defaulted to low-cost provider",
    )
