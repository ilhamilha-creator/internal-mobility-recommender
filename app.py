"""Hugging Face Spaces entrypoint (Gradio SDK used as a generic Python host).

The Space runs `python app.py`; we exec uvicorn serving src.api.main:app,
which exposes the REST API AND the built React SPA (web/dist) on one port —
$PORT if injected, else 7860 (HF Gradio default).
"""
import os
import sys

if __name__ == "__main__":
    port = os.environ.get("PORT", "7860")
    os.execvp(
        sys.executable,
        [sys.executable, "-m", "uvicorn", "src.api.main:app",
         "--host", "0.0.0.0", "--port", port],
    )
