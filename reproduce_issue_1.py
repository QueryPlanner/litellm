import litellm
import asyncio

async def test_proxy_dimensions():
    print("Testing custom proxy with custom_llm_provider='openai' and dimensions=1024")
    try:
        response = await litellm.aembedding(
            model="nvcf/nvidia/llama-3.2-nv-embedqa-1b-v2",
            custom_llm_provider="openai",
            api_base="https://example.com/api",
            api_key="sk-1234",
            input=["The quick brown fox jumps over the lazy dog."],
            dimensions=1024,
            drop_params=False,
            mock_response="mock response"
        )
        print("✅ SUCCESS! The request passed through perfectly.")
        print(f"Response: {response}")
    except Exception as e:
        print("❌ FAILED! The request was blocked.")
        print(f"Error: {repr(e)}")

    print("\nTesting drop_params=True for legacy OpenAI models (text-embedding-ada-002)")
    try:
        response = await litellm.aembedding(
            model="text-embedding-ada-002",
            custom_llm_provider="openai",
            api_base="https://example.com/api",
            api_key="sk-1234",
            input=["The quick brown fox jumps over the lazy dog."],
            dimensions=1024,
            drop_params=True, # user drops the param
            mock_response="mock response"
        )
        print("✅ SUCCESS! The parameter was correctly dropped and the request succeeded.")
        print(f"Response: {response}")
    except Exception as e:
        print("❌ FAILED! The parameter was not dropped.")
        print(f"Error: {repr(e)}")

if __name__ == "__main__":
    asyncio.run(test_proxy_dimensions())
