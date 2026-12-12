from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from guardrail_core import stream_guarded_response

app = FastAPI(title="Live Guardrail & Hallucination Monitor")


class GuardrailRequest(BaseModel):
    prompt: str
    context: str
    model: str = "llama3.2"


@app.post("/stream-guarded")
async def stream_guarded(req: GuardrailRequest):
    generator = stream_guarded_response(
        user_prompt=req.prompt,
        context=req.context,
        model=req.model,
    )
    return StreamingResponse(generator, media_type="application/x-ndjson")
