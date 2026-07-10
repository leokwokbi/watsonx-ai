import os
from dotenv import load_dotenv
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import Embeddings

load_dotenv()

embedding_model = Embeddings(
    model_id="ibm/granite-embedding-278m-multilingual",
    credentials=Credentials(
        url=os.getenv("WATSONX_URL"),
        api_key=os.getenv("WATSONX_APIKEY"),
    ),
    project_id=os.getenv("WATSONX_PROJECT_ID"),
)

texts = [
    "IBM watsonx.ai is an enterprise AI platform.",
    "Python is great for machine learning.",
]

response = embedding_model.embed_documents(texts=texts)

for i, vec in enumerate(response):
    print(f"Text {i+1}: vector dim = {len(vec)}, first 5 values = {vec[:5]}")
