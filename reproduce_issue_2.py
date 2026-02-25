from litellm import ModelResponse
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import convert_to_model_response_object
import litellm.litellm_core_utils.exception_mapping_utils as em

def reproduce_issue_2():
    print("Testing an invalid proxy payload containing '429' (like prompt_tokens: 429)")

    # A bad response where 'role' is missing or invalid, causing Pydantic validation failure.
    # The usage dict accidentally contains '429', triggering the overly aggressive rate limit regex.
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
    except Exception as e:
        # Pass the exception through LiteLLM's exception mapping
        mapped_exception = None
        try:
            mapped_exception = em.exception_type("model", e, "litellm_proxy")
        except Exception as _mapped:
            mapped_exception = _mapped
        
        print("\n=== Result of Exception Mapping ===")
        print(f"Exception Class: {type(mapped_exception).__name__}")
        print(f"Exception String:\n{str(mapped_exception)}")

        if type(mapped_exception).__name__ == "RateLimitError":
            print("\n❌ BUG TRIGGERED: A generic proxy validation error was mapped to a RateLimitError because of the number '429' in the usage field.")
        elif type(mapped_exception).__name__ == "APIResponseValidationError":
            print("\n✅ FIX SUCCESSFUL: The validation error was correctly identified as an APIResponseValidationError, overriding the aggressive rate limit regex.")
        else:
            print(f"\n❌ UNEXPECTED BEHAVIOR: Mapped to {type(mapped_exception).__name__}")

if __name__ == "__main__":
    reproduce_issue_2()
