from flask import Flask, render_template, request
from rag_simple import build_kb, search, SentenceTransformer
import os

import sys
import os
import importlib.util

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "src", "utils"))
)

# Dynamically import extract_keywords
keywords_spec = importlib.util.spec_from_file_location(
    "keywords", os.path.join(os.path.dirname(__file__), "src", "utils", "keywords.py")
)
keywords = importlib.util.module_from_spec(keywords_spec)
keywords_spec.loader.exec_module(keywords)
extract_keywords = keywords.extract_keywords

# Dynamically import ollama_explain_reason
ollama_spec = importlib.util.spec_from_file_location(
    "ollama_reason",
    os.path.join(os.path.dirname(__file__), "src", "utils", "ollama_reason.py"),
)
ollama_reason = importlib.util.module_from_spec(ollama_spec)
ollama_spec.loader.exec_module(ollama_reason)
ollama_explain_reason = ollama_reason.ollama_explain_reason

app = Flask(__name__, static_folder="templates", static_url_path="/static")


# Use the knowledge folder and support PDF extraction
KNOWLEDGE_FOLDER = "./knowledge"
os.makedirs(KNOWLEDGE_FOLDER, exist_ok=True)
MODEL = SentenceTransformer("all-MiniLM-L6-v2")
KB = build_kb(KNOWLEDGE_FOLDER, MODEL)


@app.route("/", methods=["GET", "POST"])
def index():
    results = []
    claim = ""
    keywords = []
    explanations = []
    if request.method == "POST":
        claim = request.form.get("claim", "")
        if claim.strip():
            results = search(claim, KB, MODEL)
            keywords = extract_keywords(claim)
            explanations = [
                ollama_explain_reason(claim, entry[1]["chunk"], entry[0])
                for entry in results
            ]
    results_with_reasons = []
    if results:
        for (sim, entry), reason in zip(results, explanations):
            results_with_reasons.append({"sim": sim, "entry": entry, "reason": reason})
    return render_template(
        "index.html", results=results_with_reasons, claim=claim, keywords=keywords
    )


if __name__ == "__main__":
    app.run(debug=True)
