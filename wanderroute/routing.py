"""OpenAI-compatible streaming adapter and first-crossing full re-solve policy."""

from dataclasses import asdict, dataclass
import math

from .calibration import Calibration
from .detector import CWVE


@dataclass(frozen=True)
class GenerationConfig:
    max_tokens: int = 32768
    temperature: float = 0.6
    top_p: float = 0.95
    seed: int = 0
    thinking: bool | None = True

    def __post_init__(self):
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

    def kwargs(self) -> dict:
        result = {k: v for k, v in asdict(self).items() if k != "thinking"}
        if self.thinking is not None:
            result["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": self.thinking}
            }
        return result


def stream_small(client, model: str, messages: list[dict], detector: CWVE,
                 generation: GenerationConfig, collect: bool = False) -> dict:
    """Close the small stream on crossing, completion, or exception.

    Inspect every logprob in each chunk (one chunk may contain several tokens).
    Text/reasoning chunks without token logprobs fail explicitly. For Qwen,
    prefer serving raw thinking text without a separate reasoning parser.
    """
    stream = client.chat.completions.create(
        model=model, messages=messages, stream=True, logprobs=True,
        **generation.kwargs(),
    )
    content, reasoning, logprobs = [], [], []
    finish_reason = None
    try:
        for event in stream:
            if not event.choices:  # Usage-only chunks.
                continue
            choice = event.choices[0]
            text = getattr(choice.delta, "content", None) or ""
            thought = (getattr(choice.delta, "reasoning_content", None)
                       or getattr(choice.delta, "reasoning", None) or "")
            token_info = getattr(getattr(choice, "logprobs", None), "content", None)
            if (text or thought) and not token_info:
                raise ValueError("Small server emitted text without token logprobs; "
                                 "disable reasoning parsing or use a compatible server")
            content.append(text)
            reasoning.append(thought)
            for token in token_info or ():
                step = detector.update(token.logprob)
                if collect:
                    logprobs.append(float(token.logprob))
                if step.crossed:
                    return {"routed": True, "small_tokens_observed": detector.tokens,
                            "trigger_token": detector.first_crossing,
                            "score": detector.score, "peak": detector.peak}
            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason
                break
    finally:
        stream.close()

    if detector.tokens == 0:
        raise ValueError("Small server returned no token logprobs")
    if finish_reason is None:
        raise RuntimeError("Small stream ended without a finish reason")
    result = {"routed": False, "answer": "".join(content),
              "reasoning": "".join(reasoning),
              "small_tokens_observed": detector.tokens,
              "trigger_token": None, "score": detector.score, "peak": detector.peak,
              "finish_reason": finish_reason, "truncated": finish_reason == "length"}
    if collect:
        result["logprobs"] = logprobs
    return result


def route(small_client, large_client, small_model: str, large_model: str,
          messages: list[dict], calibration: Calibration,
          generation: GenerationConfig = GenerationConfig()) -> dict:
    """Return the small answer or trigger a full re-solve with the large model."""
    result = stream_small(small_client, small_model, messages,
                          CWVE(calibration.detector, calibration.threshold), generation)
    if not result["routed"]:
        return {**result, "model": small_model, "large_tokens": 0}
    # Send the original query messages to the large model for a full re-solve.
    response = large_client.chat.completions.create(
        model=large_model, messages=messages, **generation.kwargs()
    )
    choice = response.choices[0]
    if not choice.message.content:
        raise ValueError("Large model returned no answer content")
    return {**result, "model": large_model, "answer": choice.message.content,
            "reasoning": (getattr(choice.message, "reasoning_content", None)
                          or getattr(choice.message, "reasoning", None) or ""),
            "large_tokens": (response.usage.completion_tokens if response.usage else None),
            "finish_reason": choice.finish_reason,
            "truncated": choice.finish_reason == "length"}
