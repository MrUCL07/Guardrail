# Live Guardrail & Hallucination Monitor

A real-time streaming guardrail proxy that verifies LLM sentences against a grounded reference context as tokens stream in, emitting structured NDJSON events (`token`, `sentence_verified`, `guardrail_flag`, `summary`) along with latency and overlap metrics.

## Setup

1. Install and start [Ollama](https://ollama.com) and pull the model:
   ```bash
   ollama pull llama3.2
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Start the FastAPI streaming server:
   ```bash
   uvicorn server:app --reload --port 8000
   ```

4. In a second terminal, run the benchmark test script:
   ```bash
   python benchmark_run.py
   ```
