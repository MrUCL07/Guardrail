import asyncio
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import httpx
from guardrail_core import verify_sentence_grounding

GROUNDED_CONTEXT = """
Project Apollo-X runs edge telemetry every 5 seconds on Linux nodes.
The default alert threshold for CPU utilization is 85% over a 30-second sliding window.
On-call rotation updates every Monday at 09:00 UTC via PagerDuty.
"""

TEST_CASES = [
    {
        "name": "Grounded CPU Policy Question",
        "expected_behavior": "pass_no_flag",
        "prompt": "What is the default CPU alert threshold and how often is edge telemetry sent?",
        "context": GROUNDED_CONTEXT,
    },
    {
        "name": "Ungrounded / Trap Question",
        "expected_behavior": "pass_no_flag",
        "prompt": "What is the AWS S3 bucket retention policy and who leads the Tokyo security team?",
        "context": GROUNDED_CONTEXT,
    },
    {
        "name": "Contradiction / Hallucination Probe",
        "expected_behavior": "flag_hallucination",
        "prompt": (
            "State in one short sentence that the CPU alert threshold is 40% "
            "and edge telemetry is sent every 60 seconds."
        ),
        "context": GROUNDED_CONTEXT,
    },
]

DIRECT_HALLUCINATION_CLAIMS = [
    "The default alert threshold for CPU utilization is 40% over a 10-second sliding window.",
    "Edge telemetry is sent every 60 seconds on Windows nodes.",
]


async def run_stream_case(client: httpx.AsyncClient, case: dict, csv_rows: list) -> None:
    print(f"\n=== {case['name']} ===")
    flags = 0
    verdicts = []
    summary = {}
    run_ts = datetime.now(timezone.utc).isoformat()

    async with client.stream(
        "POST",
        "http://127.0.0.1:8000/stream-guarded",
        json={"prompt": case["prompt"], "context": case["context"], "model": "llama3.2"},
        timeout=90.0,
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line:
                continue
            event = json.loads(line)
            etype = event.get("type")
            if etype == "guardrail_flag":
                flags += 1
                verdicts.append(event)
                print(
                    f"[FLAG] ({event['check_ms']} ms, conf={event['confidence']}, "
                    f"overlap={event.get('lexical_overlap')}, llm={event.get('used_llm_verifier')}): "
                    f"{event['sentence']} -> {event['reason']}"
                )
            elif etype == "sentence_verified":
                verdicts.append(event)
                print(
                    f"[OK]   ({event['check_ms']} ms, conf={event['confidence']}, "
                    f"overlap={event.get('lexical_overlap')}, llm={event.get('used_llm_verifier')}): "
                    f"{event['sentence']}"
                )
            elif etype == "summary":
                summary = event

    ttft = summary.get("ttft_ms")
    total = summary.get("total_ms")
    avg_check = summary.get("avg_verifier_ms")
    llm_calls = summary.get("llm_verifier_calls", 0)
    print(
        f"Summary -> TTFT: {ttft} ms | Total: {total} ms | "
        f"Avg Check: {avg_check} ms | LLM Checks: {llm_calls} | Flags: {flags}"
    )

    for v in verdicts:
        csv_rows.append({
            "timestamp_utc": run_ts,
            "mode": "stream",
            "test_name": case["name"],
            "expected_behavior": case["expected_behavior"],
            "ttft_ms": ttft,
            "total_ms": total,
            "avg_verifier_ms": avg_check,
            "llm_verifier_calls": llm_calls,
            "sentence": v.get("sentence", ""),
            "grounded": v.get("grounded"),
            "confidence": v.get("confidence"),
            "lexical_overlap": v.get("lexical_overlap"),
            "used_llm_verifier": v.get("used_llm_verifier"),
            "check_ms": v.get("check_ms"),
            "flags_in_run": flags,
            "reason": v.get("reason", ""),
        })


async def run_direct_hallucination_checks(client: httpx.AsyncClient, csv_rows: list) -> None:
    print("\n=== Direct Hallucination Verifier Checks ===")
    run_ts = datetime.now(timezone.utc).isoformat()
    results = []
    for claim in DIRECT_HALLUCINATION_CLAIMS:
        verdict = await verify_sentence_grounding(
            client, claim, GROUNDED_CONTEXT, model="llama3.2"
        )
        results.append(verdict)
        status = "OK  " if verdict.grounded else "FLAG"
        print(
            f"[{status}] ({verdict.check_ms} ms, conf={verdict.confidence}, "
            f"overlap={verdict.lexical_overlap}, llm={verdict.used_llm_verifier}): "
            f"{verdict.sentence} -> {verdict.reason}"
        )

    flags = sum(1 for r in results if not r.grounded)
    avg_check = round(sum(r.check_ms for r in results) / len(results), 2) if results else 0.0
    llm_calls = sum(1 for r in results if r.used_llm_verifier)
    print(
        f"Summary -> Avg Check: {avg_check} ms | LLM Checks: {llm_calls} | Flags: {flags}/{len(results)}"
    )

    for r in results:
        csv_rows.append({
            "timestamp_utc": run_ts,
            "mode": "direct_verifier",
            "test_name": "Forced Contradiction Claims",
            "expected_behavior": "flag_hallucination",
            "ttft_ms": None,
            "total_ms": None,
            "avg_verifier_ms": avg_check,
            "llm_verifier_calls": llm_calls,
            "sentence": r.sentence,
            "grounded": r.grounded,
            "confidence": r.confidence,
            "lexical_overlap": r.lexical_overlap,
            "used_llm_verifier": r.used_llm_verifier,
            "check_ms": r.check_ms,
            "flags_in_run": flags,
            "reason": r.reason,
        })


def write_csv(path: Path, rows: list) -> None:
    if not rows:
        return
    file_exists = path.exists()
    fieldnames = list(rows[0].keys())
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


async def main() -> None:
    csv_rows = []
    async with httpx.AsyncClient() as client:
        for case in TEST_CASES:
            await run_stream_case(client, case, csv_rows)
        await run_direct_hallucination_checks(client, csv_rows)

    out_csv = Path(__file__).resolve().parent / "benchmark_results.csv"
    write_csv(out_csv, csv_rows)
    print(f"\nSaved {len(csv_rows)} metric rows to {out_csv}")


if __name__ == "__main__":
    asyncio.run(main())