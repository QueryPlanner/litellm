# Issue: `dimensions` blocked on OpenAI-compatible proxy endpoints

## Description
Users are encountering a `litellm.UnsupportedParamsError` when using custom embedding models (like `nvcf/nvidia/llama-3.2-nv-embedqa-1b-v2`) behind an OpenAI-compatible proxy endpoint. 

When the user specifies `custom_llm_provider: openai` to route the request and provides a `dimensions` parameter, LiteLLM incorrectly blocks the request, assuming `dimensions` is only supported by OpenAI's official `text-embedding-3` models.

## How to Reproduce
Run the provided `reproduce_issue_1.py` script. Before this fix, it would immediately raise an `UnsupportedParamsError` because the proxy endpoint specifies `custom_llm_provider="openai"` and passed the `dimensions` argument. 

Additionally, setting `drop_params=True` to bypass the error message previously did not actually pop the `dimensions` parameter from the payload, continuing to cause failures.

## Root Cause
In `litellm/utils.py`, there was a hardcoded validation:
```python
    elif custom_llm_provider == "openai":
        if (
            model is not None
            and "text-embedding-3" not in model
            and "dimensions" in non_default_params.keys()
        ):
            raise UnsupportedParamsError(...)
```
This broke OpenAI-compatible proxy endpoints that route to external models (e.g., NVIDIA, vLLM) that *do* support the `dimensions` payload.

## The Fix
The logic has been updated to:
1. Actually drop the `dimensions` parameter if `drop_params=True` is set, allowing requests to proceed gracefully.
2. Only raise the `UnsupportedParamsError` for explicit legacy OpenAI models that are known to reject it (e.g., `text-embedding-ada-002`).

Running `python3 reproduce_issue_1.py` on this branch will now output:
```
Testing custom proxy with custom_llm_provider='openai' and dimensions=1024
✅ SUCCESS! The request passed through perfectly.
Response: EmbeddingResponse(model='nvcf/nvidia/llama-3.2-nv-embedqa-1b-v2', data=[Embedding(embedding='mock response', index=0, object='embedding')], object='list', usage=Usage(completion_tokens=0, prompt_tokens=10, total_tokens=0, completion_tokens_details=None, prompt_tokens_details=None))

Testing drop_params=True for legacy OpenAI models (text-embedding-ada-002)
✅ SUCCESS! The parameter was correctly dropped and the request succeeded.
Response: EmbeddingResponse(model='text-embedding-ada-002', data=[Embedding(embedding='mock response', index=0, object='embedding')], object='list', usage=Usage(completion_tokens=0, prompt_tokens=10, total_tokens=0, completion_tokens_details=None, prompt_tokens_details=None))
```
