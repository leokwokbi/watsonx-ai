import os
from dotenv import load_dotenv
from ibm_watsonx_ai import APIClient, Credentials

load_dotenv()

client = APIClient(
    credentials=Credentials(
        url=os.getenv("WATSONX_URL"),
        api_key=os.getenv("WATSONX_APIKEY"),
    ),
    project_id=os.getenv("WATSONX_PROJECT_ID"),
)

print("✓ Connected to watsonx.ai")
print("\nAvailable foundation models:")
specs = client.foundation_models.get_model_specs()
for m in specs.get("resources", []):
    print(f"  - {m['model_id']}")
