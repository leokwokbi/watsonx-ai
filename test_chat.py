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

messages = [
    {"role": "system", "content": "You are a helpful AI assistant."},
    {"role": "user",   "content": "What are the key features of watsonx.ai?"},
]

response = model.chat(messages=messages)
print(response["choices"][0]["message"]["content"])
