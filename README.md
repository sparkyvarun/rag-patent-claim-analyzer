# RAG Patent Claim Analyzer

A Retrieval-Augmented Generation (RAG) web app for analyzing patent claims against technical standards (PDFs) using LLMs (Ollama) and semantic search.

---

![UI Screenshot](docs/screenshot-ui.png.png)

---

## Features
- Upload and analyze patent claims against a knowledge base of technical standards (PDFs)
- Extracts keywords from claims
- Uses Sentence Transformers for semantic search
- Provides LLM-generated explanations and mapping ratings (high/medium/low) for each result
- Professional, responsive web UI (Flask, HTML, CSS)
- Easy to extend with new models or standards

## Demo

![Results Screenshot (Multiple Results)](docs/screenshot-results.png%20(2).png)
![Results Screenshot (Single Result)](docs/screenshot-results.png.png)

---

## Quickstart

### 1. Clone the repository
```sh
git clone https://github.com/yourusername/rag-patent-claim-analyzer.git
cd rag-patent-claim-analyzer
```

### 2. Install Python dependencies
```sh
pip install -r requirements.txt
```

### 3. Install and run Ollama
- Download and install Ollama: https://ollama.com/download
- Pull a model (e.g., llama3):
  ```sh
  ollama pull llama3
  ollama serve
  ```

### 4. Add your standards
- Place your PDF files in the `knowledge/` folder.

### 5. Run the app
```sh
python app.py
```
- Open your browser to `http://localhost:5000`

---

## Project Structure
```
├── app.py                  # Main Flask app
├── rag_simple.py           # RAG logic (PDF parsing, search)
├── knowledge/              # Folder for PDF standards
├── src/
│   └── utils/
│       ├── keywords.py     # Keyword extraction
│       └── ollama_reason.py# LLM explanation logic
├── templates/
│   ├── index.html          # Main UI
│   └── styles.css          # CSS styles
└── requirements.txt        # Python dependencies
```

---

## Screenshots

### Main UI
![Main UI](docs/screenshot-ui.png.png)

### Results Table (Multiple Results)
![Results Table (Multiple Results)](docs/screenshot-results.png%20(2).png)

### Results Table (Single Result)
![Results Table (Single Result)](docs/screenshot-results.png.png)

---

## How it Works
1. User enters a patent claim and clicks Analyze.
2. The app extracts keywords and computes an embedding for the claim.
3. All PDFs in `knowledge/` are parsed and chunked; embeddings are computed for each chunk.
4. The app finds the most relevant chunks using semantic similarity.
5. For each result, the app:
    - Extracts keywords
    - Calls Ollama to generate a reason and mapping rating (high/medium/low)
6. Results, keywords, and explanations are displayed in a table.

---

## Requirements
- Python 3.10+
- pip
- Ollama (local LLM server)
- Modern browser

---

## Customization
- Add more PDFs to `knowledge/` to expand your knowledge base.
- Change the LLM model in `src/utils/ollama_reason.py` (e.g., to `mistral`, `phi3`, etc.)
- Adjust UI in `templates/index.html` and `templates/styles.css`.

---

## License
MIT

---

## Credits
- [Ollama](https://ollama.com/)
- [Sentence Transformers](https://www.sbert.net/)
- [PyPDF](https://pypdf.readthedocs.io/)

---

## Example Screenshots

Add your own screenshots to the `docs/` folder and update the links above.
