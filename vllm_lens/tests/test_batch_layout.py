"""Regression tests: steering, hooks and capture must not depend on the attention backend, and position-indexed
steering must use the true absolute position on decode steps.

Before the fix, the worker hooks located requests in the flattened batch through the attention metadata:

- Backends whose metadata has no ``query_start_loc`` (FlashInfer / TRT-LLM, vLLM's default on Blackwell GPUs)
  made every hook return early with only a log warning: steering vectors and hooks were silently not applied and
  ``output_residual_stream`` came back empty.
- The absolute position of a request's first scheduled token was read as ``attn_metadata.seq_lens``, but
  ``attn_metadata`` is a dict keyed by layer name, so it was always ``None`` and the position fell back to 0. On
  every decode step the vectors for position 0 were re-applied to the newly generated token.
"""

import gc
import importlib.util

import pytest
import torch
from vllm import LLM, SamplingParams

from vllm_lens import SteeringVector

from .conftest import LAYER_IDX, MODEL_NAME, PROMPT

MAX_TOKENS = 16
BACKENDS = ["FLASHINFER", "TRITON_ATTN"]


@pytest.fixture(scope="module", params=BACKENDS)
def llm_backend(request):
    # Skip only when the backend is genuinely not installed: any other engine failure must fail the test, since
    # silently not exercising a backend is the failure mode these tests guard against.
    if request.param == "FLASHINFER" and importlib.util.find_spec("flashinfer") is None:
        pytest.skip("flashinfer not installed")
    llm = LLM(
        model=MODEL_NAME,
        dtype="auto",
        gpu_memory_utilization=0.3,
        attention_backend=request.param,
        enable_prefix_caching=False,
        seed=0,
    )
    yield llm
    del llm
    gc.collect()
    torch.cuda.empty_cache()


def _prompt_ids(llm: LLM) -> list[int]:
    return llm.get_tokenizer()(PROMPT).input_ids


def _vector(llm: LLM) -> torch.Tensor:
    """Fixed random direction, same magnitude as the other steering tests (randn * 10)."""
    probe = llm.generate(
        {"prompt_token_ids": _prompt_ids(llm)},
        SamplingParams(max_tokens=1, extra_args={"output_residual_stream": [LAYER_IDX]}),
        use_tqdm=False,
    )[0]
    hidden_dim = probe.activations["residual_stream"].shape[-1]  # type: ignore[reportAttributeAccessIssue]
    return torch.randn(hidden_dim, generator=torch.Generator().manual_seed(0)) * 10.0


def _greedy(llm: LLM, extra: dict, max_tokens: int = MAX_TOKENS):
    o = llm.generate(
        {"prompt_token_ids": _prompt_ids(llm)},
        SamplingParams(max_tokens=max_tokens, temperature=0.0, logprobs=0, extra_args=extra),
        use_tqdm=False,
    )[0].outputs[0]
    toks = list(o.token_ids)
    return toks, [o.logprobs[i][t].logprob for i, t in enumerate(toks)]


def _teacher_forced(llm: LLM, toks: list[int], extra: dict) -> list[float]:
    ids = _prompt_ids(llm)
    full = ids + toks
    o = llm.generate(
        {"prompt_token_ids": full},
        SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0, extra_args=extra),
        use_tqdm=False,
    )[0]
    return [o.prompt_logprobs[i][full[i]].logprob for i in range(len(ids), len(full))]


def test_residual_stream_capture(llm_backend):
    o = llm_backend.generate(
        {"prompt_token_ids": _prompt_ids(llm_backend)},
        SamplingParams(max_tokens=4, extra_args={"output_residual_stream": [LAYER_IDX]}),
        use_tqdm=False,
    )[0]
    acts = getattr(o, "activations", None)
    assert acts is not None, "no activations captured"
    # one row per forward-pass token: the prompt plus every generated token but the last
    assert acts["residual_stream"].shape[-2] == len(_prompt_ids(llm_backend)) + 4 - 1


def test_steering_is_applied(llm_backend):
    vec = _vector(llm_backend)
    base, _ = _greedy(llm_backend, {})
    steered, _ = _greedy(
        llm_backend,
        {"apply_steering_vectors": [SteeringVector(activations=vec[None, None], layer_indices=[LAYER_IDX])]},
    )
    assert steered != base


def test_position_indexed_steering_on_decode(llm_backend):
    """A vector on position 0 only reaches later tokens through the KV cache, so token-by-token generation must
    match one teacher-forced prefill of the same tokens with the same steering."""
    vec = _vector(llm_backend)

    def sv():
        return SteeringVector(activations=vec[None, None], layer_indices=[LAYER_IDX], position_indices=[0])

    toks, lp_decode = _greedy(llm_backend, {"apply_steering_vectors": [sv()]})
    lp_prefill = _teacher_forced(llm_backend, toks, {"apply_steering_vectors": [sv()]})
    lp_unsteered = _teacher_forced(llm_backend, toks, {})
    gap = max(abs(a - b) for a, b in zip(lp_decode, lp_prefill))
    effect = max(abs(a - b) for a, b in zip(lp_prefill, lp_unsteered))
    assert effect > 0.1, f"steering at position 0 had no measurable effect ({effect:.3f})"
    assert gap < 0.5, f"decode diverges from prefill by {gap:.2f} nats: position-0 vector re-applied on decode?"
