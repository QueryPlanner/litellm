import pytest
from litellm import APIResponseValidationError, ModelResponse
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import convert_to_model_response_object
import litellm.litellm_core_utils.exception_mapping_utils as em

def test_convert_dict_to_response_ratelimit_bug():
    # Provide a dictionary that fails validation (e.g. invalid role)
    # AND contains the number 429 in a way that previously triggered the RateLimit regex.
    bad_response = {
        "choices": [{"message": {"role": "invalid_role", "content": "test"}}],
        "usage": {"prompt_tokens": 429}
    }

    try:
        convert_to_model_response_object(
            response_object=bad_response,
            model_response_object=ModelResponse(),
            response_type="completion"
        )
        assert False, "Should have raised an exception"
    except Exception as e:
        # Pass it through exception mapping
        res = em.exception_type("model", e, "litellm_proxy")
        print("Mapped exception type:", type(res))
        assert isinstance(res, APIResponseValidationError), f"Expected APIResponseValidationError, got {type(res)}"

