import os
from dotenv import load_dotenv
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference

load_dotenv()

model = ModelInference(
    model_id="meta-llama/llama-3-3-70b-instruct",
    credentials=Credentials(
        url=os.getenv("WATSONX_URL"),
        api_key=os.getenv("WATSONX_APIKEY"),
    ),
    project_id=os.getenv("WATSONX_PROJECT_ID"),
)

print("Streaming response:\n")
for chunk in model.chat_stream(
    messages=[{"role": "user", "content": "List 5 use cases for generative AI."}]
):
    choices = chunk.get("choices", [])
    if choices:
        delta = choices[0].get("delta", {}).get("content", "")
        print(delta, end="", flush=True)
print()  # newline after stream ends
