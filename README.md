# watsonx.ai Python SDK — Inference Testing

A collection of Python test scripts for IBM watsonx.ai using the `ibm-watsonx-ai` SDK.

## Requirements

- Python 3.12+ (tested on Python 3.12.3 in WSL Ubuntu)
- WSL (Ubuntu) or any Linux/macOS terminal
- IBM Cloud account with:
  - An **API key** (IBM Cloud → Manage → Access (IAM) → API keys)
  - A **watsonx.ai project** with a **Watson Machine Learning** service associated
  - Your **Service URL** (e.g. `https://us-south.ml.cloud.ibm.com`)

> **Important:** Your watsonx.ai project must have a Watson Machine Learning service instance associated, or all API calls will return `403 no_associated_service_instance_error`.  
> Fix: Project → **Manage** → **Services & integrations** → **Associate service** → select your WML instance.

## Setup

### 1. Create and activate the virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install ibm-watsonx-ai python-dotenv
```

### 3. Configure credentials

Copy the example env file and fill in your credentials:

```bash
cp .env.example .env
nano .env
```

`.env` contents:

```
WATSONX_APIKEY=your_ibm_cloud_api_key_here
WATSONX_PROJECT_ID=your_project_id_here
WATSONX_URL=https://us-south.ml.cloud.ibm.com
```

> **Note:** Never commit `.env` to Git. It is already listed in `.gitignore`.

## Test Scripts

Run everything with one command:

```bash
python run_all_tests.py
```

Or run individual scripts:

| Script | What it tests | API used |
|---|---|---|
| `test_connection.py` | Verifies credentials and lists available foundation models | `foundation_models.get_model_specs()` |
| `test_generate.py` | Single prompt → text generation via chat API | `model.chat()` |
| `test_stream.py` | Token-by-token streaming generation | `model.chat_stream()` |
| `test_embeddings.py` | Text → embedding vectors | `Embeddings.embed_documents()` |
| `test_chat.py` | Multi-turn chat with a system prompt | `model.chat()` |

## Models Used

| Script | Model ID |
|---|---|
| `test_generate.py` | `meta-llama/llama-3-3-70b-instruct` |
| `test_stream.py` | `meta-llama/llama-3-3-70b-instruct` |
| `test_embeddings.py` | `ibm/granite-embedding-278m-multilingual` |
| `test_chat.py` | `meta-llama/llama-3-3-70b-instruct` |

> Run `test_connection.py` first to see exactly which models are available in your environment, then update the `model_id` in any script accordingly.

## Running the Tests

Always activate the venv first:

```bash
source .venv/bin/activate
```

Run in this recommended order:

```bash
# 1. Verify your credentials and list available models
python test_connection.py

# 2. Basic text generation
python test_generate.py

# 3. Streaming generation
python test_stream.py

# 4. Embeddings
python test_embeddings.py

# 5. Chat (messages API)
python test_chat.py
```

## Project Structure

```
watsonx-ai/
├── .env                # Your credentials (not committed to Git)
├── .env.example        # Credential template
├── test_connection.py
├── test_generate.py
├── test_stream.py
├── test_embeddings.py
├── test_chat.py
└── .venv/              # Virtual environment
```

## Common Errors

| Error | Cause | Fix |
|---|---|---|
| `401 Unauthorized` | Invalid or expired API key | Regenerate key in IBM Cloud IAM |
| `403 no_associated_service_instance_error` | Project not linked to a WML instance | Project → Manage → Services & integrations → Associate a Watson Machine Learning service |
| `ModelNotSupported` | Model ID not available in your region | Run `test_connection.py` to list supported models, then update `model_id` |
| `ConnectionError` | Wrong service URL | Verify `WATSONX_URL` matches your IBM Cloud region (e.g. `us-south`, `eu-de`, `jp-tok`) |
| `IndexError` on streaming | Empty end-of-stream chunk | Guard with `if choices:` before accessing `choices[0]` — already handled in `test_stream.py` |

## Useful Links

- [watsonx.ai Documentation](https://www.ibm.com/docs/en/watsonx-as-a-service)
- [ibm-watsonx-ai SDK on PyPI](https://pypi.org/project/ibm-watsonx-ai/)
- [IBM Cloud IAM API Keys](https://cloud.ibm.com/iam/apikeys)
- [watsonx.ai Studio](https://dataplatform.cloud.ibm.com)
- [Foundation Model Lifecycle](https://dataplatform.cloud.ibm.com/docs/content/wsj/analyze-data/fm-model-lifecycle.html?context=wx)
