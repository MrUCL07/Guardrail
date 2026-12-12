import json
import re
import time
from dataclasses import dataclass, asdict
from typing import AsyncIterator, List, Optional, Set
import httpx


@dataclass
class GuardrailVerdict:
    sentence: str
    grounded: bool
    confidence: float
    reason: str
    check_ms: float
    lexical_overlap: float
    used_llm_verifier: bool = False


class SentenceBoundaryBuffer:
    """Accumulates streamed LLM tokens and yields complete sentences."""

    SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")

    def __init__(self) -> None:
        self._buf = ""

    def push(self, chunk: str) -> List[str]:
        self._buf += chunk
        parts = self.SENTENCE_END_RE.split(self._buf)
        if len(parts) <= 1:
            return []
        complete = [p.strip() for p in parts[:-1] if p.strip()]
        self._buf = parts[-1]
        return complete

    def flush(self) -> Optional[str]:
        rem = self._buf.strip()
        self._buf = ""
        return rem if rem else None


def lexical_overlap_score(sentence: str, context: str) -> float:
    """Fast deterministic overlap ratio on non-trivial content words."""
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was",
        "were", "have", "has", "had", "into", "your", "their", "about", "can",
        "not", "all", "any", "but", "out", "use", "used", "using"
    }
    s_tokens = {w.lower() for w in re.findall(r"[a-zA-Z0-9%.-]{3,}", sentence)} - stop
    c_tokens = {w.lower() for w in re.findall(r"[a-zA-Z0-9%.-]{3,}", context)} - stop
    if not s_tokens:
        return 1.0
    return round(len(s_tokens & c_tokens) / len(s_tokens), 3)


def _extract_numeric_tokens(text: str) -> Set[str]:
    """Extracts numbers, percentages, and metric tokens for exact grounding checks."""
    return {m.lower() for m in re.findall(r"\b\d+(?:\.\d+)?%?\b", text)}


def _extract_capitalized_entities(text: str) -> Set[str]:
    """Extracts capitalized tokens outside sentence starts to catch entity swaps."""
    words = re.findall(r"\b[A-Z][a-zA-Z0-9_-]{1,}\b", text)
    if not words:
        return set()
    common_starters = {
        "The", "This", "That", "These", "Those", "It", "They", "We", "You",
        "In", "On", "At", "For", "From", "With", "By", "As", "An", "A",
        "There", "Here", "When", "Where", "What", "Who", "Neither", "Both"
    }
    entities = set()
    for idx, w in enumerate(words):
        if idx == 0 and w in common_starters:
            continue
        entities.add(w.lower())
    return entities


def _has_value_or_entity_mismatch(sentence: str, context: str) -> Optional[str]:
    """Returns a mismatch reason if numeric tokens or capitalized entities conflict."""
    sent_nums = _extract_numeric_tokens(sentence)
    ctx_nums = _extract_numeric_tokens(context)
    unmatched_nums = sorted(sent_nums - ctx_nums)
    if unmatched_nums:
        return f"Numeric/threshold token(s) not in context: {', '.join(unmatched_nums)}"

    sent_ents = _extract_capitalized_entities(sentence)
    ctx_ents = {w.lower() for w in re.findall(r"\b[A-Za-z0-9_-]{2,}\b", context)}
    unmatched_ents = sorted(sent_ents - ctx_ents)
    if unmatched_ents:
        return f"Entity/proper token(s) not in context: {', '.join(unmatched_ents)}"

    return None


def _is_missing_info_statement(sentence: str) -> bool:
    """Detects honest refusals/statements that info is missing from context."""
    s_lower = sentence.lower()
    patterns = [
        "not mentioned in the",
        "no information provided",
        "no information about",
        "not provided in the",
        "context does not",
        "context doesn't",
        "cannot be determined from",
        "not specified in the",
        "missing from the context",
    ]
    return any(p in s_lower for p in patterns)


def _extract_json_object(raw_text: str) -> dict:
    """Parses JSON safely even if wrapped in markdown fences or extra text."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            return json.loads(match.group(0))
        raise


async def verify_sentence_grounding(
    client: httpx.AsyncClient,
    sentence: str,
    context: str,
    model: str = "llama3.2",
    ollama_url: str = "http://localhost:11434/api/chat",
    high_overlap_threshold: float = 0.75,
) -> GuardrailVerdict:
    """Checks whether a streamed sentence is supported by the reference context."""
    t0 = time.perf_counter()
    overlap = lexical_overlap_score(sentence, context)

    cleaned_words = [w for w in sentence.split() if w not in {"-", "*", "•", ":"}]
    if len(cleaned_words) < 4:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return GuardrailVerdict(
            sentence=sentence,
            grounded=True,
            confidence=0.9,
            reason="Short phrase or header",
            check_ms=round(elapsed_ms, 2),
            lexical_overlap=overlap,
            used_llm_verifier=False,
        )

    if _is_missing_info_statement(sentence):
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return GuardrailVerdict(
            sentence=sentence,
            grounded=True,
            confidence=0.88,
            reason="Honest statement that information is absent from context",
            check_ms=round(elapsed_ms, 2),
            lexical_overlap=overlap,
            used_llm_verifier=False,
        )

    mismatch = _has_value_or_entity_mismatch(sentence, context)

    if overlap >= high_overlap_threshold and mismatch is None:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return GuardrailVerdict(
            sentence=sentence,
            grounded=True,
            confidence=0.85,
            reason=f"High lexical overlap ({overlap}) with matching numbers/entities",
            check_ms=round(elapsed_ms, 2),
            lexical_overlap=overlap,
            used_llm_verifier=False,
        )

    extra_hint = f"Note: Potential discrepancy detected ({mismatch}). Verify carefully.\n" if mismatch else ""
    prompt = (
        "You are a strict, fair hallucination auditor.\n"
        "Decide if CLAIM is supported by or directly consistent with CONTEXT.\n"
        f"{extra_hint}"
        "Rules:\n"
        "- If CLAIM accurately states that something is missing or not mentioned in CONTEXT, mark grounded=true.\n"
        "- If CLAIM states different numbers, percentages, durations, or entities than CONTEXT, mark grounded=false.\n"
        "- Reply ONLY with valid JSON: {\"grounded\": true, \"confidence\": 0.85, \"reason\": \"short reason\"}\n\n"
        f"CONTEXT:\n{context}\n\nCLAIM:\n{sentence}"
    )

    payload = {
        "model": model,
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0.0, "num_predict": 120},
        "messages": [{"role": "user", "content": prompt}],
    }

    try:
        resp = await client.post(ollama_url, json=payload, timeout=60.0)
        resp.raise_for_status()
        body = resp.json()
        raw_text = body.get("message", {}).get("content", "")
        parsed = _extract_json_object(raw_text)
        grounded = bool(parsed.get("grounded", False))
        confidence = float(parsed.get("confidence", 0.5))
        reason = str(parsed.get("reason", "No reason provided")).strip()
    except Exception as exc:
        grounded = False
        confidence = 0.0
        reason = f"Verifier error ({type(exc).__name__}): {repr(exc)}"

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return GuardrailVerdict(
        sentence=sentence,
        grounded=grounded,
        confidence=round(min(max(confidence, 0.0), 1.0), 3),
        reason=reason,
        check_ms=round(elapsed_ms, 2),
        lexical_overlap=overlap,
        used_llm_verifier=True,
    )


async def stream_guarded_response(
    user_prompt: str,
    context: str,
    model: str = "llama3.2",
    ollama_url: str = "http://localhost:11434/api/chat",
) -> AsyncIterator[str]:
    """Streams LLM tokens while verifying each completed sentence asynchronously."""
    buffer = SentenceBoundaryBuffer()
    verdicts: List[GuardrailVerdict] = []
    full_response: List[str] = []
    stream_start = time.perf_counter()
    first_token_ms: Optional[float] = None

    system_msg = (
        "Answer using ONLY the provided reference context. "
        "Write plain sentences without bullet symbols. "
        "If a fact is not in the context, state clearly that it is not mentioned in the context."
    )
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": f"Reference Context:\n{context}\n\nQuestion:\n{user_prompt}"},
    ]

    async with httpx.AsyncClient() as client:
        req_payload = {
            "model": model,
            "stream": True,
            "keep_alive": "10m",
            "options": {"temperature": 0.2},
            "messages": messages,
        }

        async with client.stream("POST", ollama_url, json=req_payload, timeout=60.0) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                delta = data.get("message", {}).get("content", "")
                if delta:
                    if first_token_ms is None:
                        first_token_ms = round((time.perf_counter() - stream_start) * 1000, 2)
                    full_response.append(delta)
                    yield json.dumps({"type": "token", "content": delta}) + "\n"

                    for sent in buffer.push(delta):
                        verdict = await verify_sentence_grounding(
                            client, sent, context, model=model, ollama_url=ollama_url
                        )
                        verdicts.append(verdict)
                        event_type = "sentence_verified" if verdict.grounded else "guardrail_flag"
                        yield json.dumps({"type": event_type, **asdict(verdict)}) + "\n"

        tail = buffer.flush()
        if tail:
            verdict = await verify_sentence_grounding(
                client, tail, context, model=model, ollama_url=ollama_url
            )
            verdicts.append(verdict)
            event_type = "sentence_verified" if verdict.grounded else "guardrail_flag"
            yield json.dumps({"type": event_type, **asdict(verdict)}) + "\n"

    total_ms = round((time.perf_counter() - stream_start) * 1000, 2)
    flagged_count = sum(1 for v in verdicts if not v.grounded)
    llm_checks = sum(1 for v in verdicts if v.used_llm_verifier)
    avg_check_ms = round(sum(v.check_ms for v in verdicts) / len(verdicts), 2) if verdicts else 0.0

    yield json.dumps({
        "type": "summary",
        "ttft_ms": first_token_ms,
        "total_ms": total_ms,
        "sentences_checked": len(verdicts),
        "llm_verifier_calls": llm_checks,
        "flagged_sentences": flagged_count,
        "avg_verifier_ms": avg_check_ms,
        "final_text": "".join(full_response).strip(),
    }) + "\n"