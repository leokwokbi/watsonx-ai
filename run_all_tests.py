import os
import sys
import traceback
from dotenv import load_dotenv
from ibm_watsonx_ai import APIClient, Credentials
from ibm_watsonx_ai.foundation_models import ModelInference, Embeddings

load_dotenv()

# ── Shared config ──────────────────────────────────────────────────────────────
credentials = Credentials(
    url=os.getenv("WATSONX_URL"),
    api_key=os.getenv("WATSONX_APIKEY"),
)
project_id = os.getenv("WATSONX_PROJECT_ID")
chat_model_id = "meta-llama/llama-3-3-70b-instruct"
embed_model_id = "ibm/granite-embedding-278m-multilingual"

PASS = "  ✓ PASS"
FAIL = "  ✗ FAIL"

results = {}

def section(title):
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")

# ── Test 1: Connection ─────────────────────────────────────────────────────────
section("TEST 1 — Connection & Available Models")
try:
    client = APIClient(credentials=credentials, project_id=project_id)
    specs = client.foundation_models.get_model_specs()
    models = [m["model_id"] for m in specs.get("resources", [])]
    print(f"  Connected to: {os.getenv('WATSONX_URL')}")
    print(f"  Available models ({len(models)}):")
    for m in models:
        print(f"    - {m}")
    results["Connection"] = True
    print(PASS)
except Exception:
    traceback.print_exc()
    results["Connection"] = False
    print(FAIL)

# ── Test 2: Text Generation ────────────────────────────────────────────────────
section("TEST 2 — Text Generation (chat)")
try:
    model = ModelInference(
        model_id=chat_model_id,
        credentials=credentials,
        project_id=project_id,
    )
    prompt = "Explain what IBM watsonx.ai is in 3 sentences."
    print(f"  Prompt : {prompt}\n")
    response = model.chat(messages=[{"role": "user", "content": prompt}])
    print("  Response:", response["choices"][0]["message"]["content"])
    results["Text Generation"] = True
    print(PASS)
except Exception:
    traceback.print_exc()
    results["Text Generation"] = False
    print(FAIL)

# ── Test 3: Streaming ──────────────────────────────────────────────────────────
section("TEST 3 — Streaming Generation (chat_stream)")
try:
    model = ModelInference(
        model_id=chat_model_id,
        credentials=credentials,
        project_id=project_id,
    )
    print("  Streaming response:\n")
    for chunk in model.chat_stream(
        messages=[{"role": "user", "content": "List 5 use cases for generative AI."}]
    ):
        choices = chunk.get("choices", [])
        if choices:
            delta = choices[0].get("delta", {}).get("content", "")
            print(delta, end="", flush=True)
    print()
    results["Streaming"] = True
    print(PASS)
except Exception:
    traceback.print_exc()
    results["Streaming"] = False
    print(FAIL)

# ── Test 4: Embeddings ─────────────────────────────────────────────────────────
section("TEST 4 — Text Embeddings")
try:
    embedding_model = Embeddings(
        model_id=embed_model_id,
        credentials=credentials,
        project_id=project_id,
    )
    texts = [
        "IBM watsonx.ai is an enterprise AI platform.",
        "Python is great for machine learning.",
    ]
    vectors = embedding_model.embed_documents(texts=texts)
    for i, vec in enumerate(vectors):
        print(f"  Text {i+1}: vector dim = {len(vec)}, first 5 values = {vec[:5]}")
    results["Embeddings"] = True
    print(PASS)
except Exception:
    traceback.print_exc()
    results["Embeddings"] = False
    print(FAIL)

# ── Test 5: Multi-turn Chat ────────────────────────────────────────────────────
section("TEST 5 — Multi-turn Chat (system + user)")
try:
    model = ModelInference(
        model_id=chat_model_id,
        credentials=credentials,
        project_id=project_id,
    )
    messages = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user",   "content": "What are the key features of watsonx.ai?"},
    ]
    response = model.chat(messages=messages)
    print("  Response:", response["choices"][0]["message"]["content"])
    results["Multi-turn Chat"] = True
    print(PASS)
except Exception:
    traceback.print_exc()
    results["Multi-turn Chat"] = False
    print(FAIL)

# ── Summary ────────────────────────────────────────────────────────────────────
section("SUMMARY")
all_passed = True
for name, passed in results.items():
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"  {status}  {name}")
    if not passed:
        all_passed = False

print(f"\n{'─' * 60}")
if all_passed:
    print("  All tests passed ✓")
else:
    print("  Some tests failed — see output above for details.")
print(f"{'─' * 60}\n")

sys.exit(0 if all_passed else 1)
