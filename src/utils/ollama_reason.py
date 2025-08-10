import requests


def ollama_explain_reason(
    claim: str, chunk: str, score: float, model: str = "llama3"
) -> str:
    """
    Use Ollama to generate a short explanation for why a chunk is relevant to the claim, given the similarity score.
    """
    prompt = f"""
You are a patent analysis assistant. Given a patent claim and a section from a technical standard (referred to as 'the standard'), and their similarity score ({score:.2f}), do the following:

1. Rate the mapping between the claim and the standard as 'high', 'medium', or 'low'.
2. If the rating is 'high', respond: 'Rating: high. The standard describes [common elements].'
3. If the rating is 'medium' or 'low', respond: 'Rating: medium. The standard describes [common elements], however, the standard does not disclose the element of [missing elements from the claim].' (or use 'low' as appropriate).
4. Do not use the word 'chunk'.
5. Be concise and specific.

Format your answer as:
Rating: <high/medium/low>. The standard describes <common elements>[, however, the standard does not disclose the element of <missing elements from the claim>].

Claim:
{claim}

Standard:
{chunk}
"""
    try:
        # Try /api/chat (newer Ollama)
        response = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            },
            timeout=100,
        )
        if response.status_code == 404:
            # Fallback to /api/generate (older Ollama)
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=100,
            )
        response.raise_for_status()
        data = response.json()
        # /api/chat response
        if "message" in data and "content" in data["message"]:
            return data["message"]["content"]
        elif (
            "messages" in data
            and isinstance(data["messages"], list)
            and data["messages"]
        ):
            return data["messages"][-1].get("content", "No explanation generated.")
        # /api/generate response
        if "response" in data:
            return data["response"]
        return "No explanation generated."
    except Exception as e:
        return f"[Ollama error: {e}]"
