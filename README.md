# PDF Reader Assistant

An AI-powered document assistant that answers questions based on an uploaded PDF and provides page-level source references.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-Responses_API-412991?logo=openai&logoColor=white)

## Why I built this

This portfolio project demonstrates a practical Retrieval-Augmented Generation (RAG) workflow: extracting information from a real document, retrieving relevant passages, and asking a language model to answer only from that evidence.

## Features

- Upload and process a text-based PDF in memory
- Split extracted text into overlapping, page-aware sections
- Retrieve relevant sections using TF-IDF and cosine similarity
- Generate a grounded answer with the OpenAI Responses API
- Display the source excerpts and page numbers used for each answer
- Fall back to retrieval-only mode when no API key is provided
- Keep API keys and uploaded documents out of the repository

## How it works

1. `pypdf` extracts text from each PDF page.
2. The text is normalized and split into overlapping chunks.
3. `scikit-learn` creates an in-memory TF-IDF index.
4. The user question is compared with the indexed chunks using cosine similarity.
5. The most relevant chunks are sent to the language model as constrained context.
6. The assistant returns an answer with page references and exposes the retrieved sources.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/LakeLabsAI/pdf-reader-assistant.git
cd pdf-reader-assistant
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the app

```bash
streamlit run app.py
```

Enter an OpenAI API key in the sidebar. Alternatively, copy `.env.example` to `.env` and provide the variables through your preferred environment-loading method.

## Tests

```bash
pip install -r requirements-dev.txt
python -m unittest discover -s tests
ruff check .
```

## Privacy and limitations

- Uploaded PDFs are processed in memory and are not intentionally stored by the app.
- Retrieved text is sent to the OpenAI API only when an API key is supplied and a question is asked.
- Scanned image-only PDFs require OCR, which is outside the scope of this prototype.
- TF-IDF is intentionally used as a transparent, lightweight retrieval baseline. A production version could add embeddings, persistent vector storage, access controls, evaluation, monitoring, and OCR.

## Technology

Python · Streamlit · OpenAI Responses API · pypdf · scikit-learn · pytest · Ruff

## License

This project is licensed under the MIT License.
