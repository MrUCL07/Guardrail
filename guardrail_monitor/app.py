import csv
import html
import json
import time
from pathlib import Path
import httpx
import pandas as pd
import streamlit as st
from privacy_and_media import (
    analyze_image_deepfake_heuristics,
    format_forensics_context,
    mask_sensitive_text,
)

st.set_page_config(
    page_title="SentinelGuard AI — Connected Guardrail, PII Masking & Media Forensics",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    code, pre, .mono {
        font-family: 'JetBrains Mono', monospace;
    }
    .sg-hero {
        padding: 1.3rem 1.55rem;
        border-radius: 18px;
        background: linear-gradient(125deg, #090d16 0%, #1e1b4b 38%, #6d28d9 72%, #ec4899 100%);
        color: #ffffff;
        margin-bottom: 1rem;
        box-shadow: 0 14px 34px rgba(109, 40, 217, 0.24);
    }
    .sg-hero h1 {
        margin: 0;
        font-size: 1.7rem;
        font-weight: 800;
        color: #ffffff;
    }
    .sg-hero p {
        margin: 0.35rem 0 0 0;
        color: #f3e8ff;
        font-size: 0.95rem;
    }
    .pipeline-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 12px;
        padding: 0.65rem 0.95rem;
        margin-bottom: 1rem;
        font-size: 0.88rem;
        font-weight: 700;
        color: #0f172a;
    }
    .p-step {
        background: #ede9fe;
        color: #5b21b6;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
    }
    .p-step.active {
        background: #dcfce7;
        color: #166534;
    }
    .stream-panel {
        background: #0b1120;
        color: #f1f5f9;
        padding: 1rem 1.15rem;
        border-radius: 14px;
        border: 1px solid #334155;
        border-left: 5px solid #22d3ee;
        min-height: 92px;
        font-size: 1rem;
        line-height: 1.55;
        margin-bottom: 0.9rem;
    }
    .verdict-ok {
        background: linear-gradient(90deg, #ecfdf5 0%, #d1fae5 100%);
        border: 1px solid #34d399;
        border-left: 5px solid #059669;
        color: #064e3b;
        padding: 0.7rem 0.95rem;
        border-radius: 12px;
        margin-bottom: 0.55rem;
        font-size: 0.92rem;
    }
    .verdict-flag {
        background: linear-gradient(90deg, #fff1f2 0%, #ffe4e6 100%);
        border: 1px solid #fb7185;
        border-left: 5px solid #e11d48;
        color: #881337;
        padding: 0.7rem 0.95rem;
        border-radius: 12px;
        margin-bottom: 0.55rem;
        font-size: 0.92rem;
    }
    .masked-box {
        background: linear-gradient(135deg, #090d16 0%, #172554 100%);
        color: #67e8f9;
        padding: 1rem 1.15rem;
        border-radius: 14px;
        border: 1px solid #38bdf8;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.9rem;
        white-space: pre-wrap;
        margin-top: 0.4rem;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-bottom: 3px solid #8b5cf6;
        border-radius: 12px;
        padding: 0.65rem 0.85rem;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #7c3aed 0%, #ec4899 100%);
        color: #ffffff;
        border: none;
        font-weight: 700;
        border-radius: 12px;
    }
    </style>
    <div class="sg-hero">
        <h1>🛡️ SentinelGuard AI — Unified Safety Pipeline</h1>
        <p>Deepfake Image Triage → PII Data Masking → Live Hallucination-Guarded Streaming</p>
    </div>
    """,
    unsafe_allow_html=True,
)

DEFAULT_CONTEXT = (
    "Incident ticket #4092 was reported by ananya.rao@sentinel-ops.io or +91 98400 11223 "
    "from IP 192.168.10.45. The incident reviewer for this ticket is Vikram."
)

if "image_report" not in st.session_state:
    st.session_state["image_report"] = None
if "auto_attach_pending" not in st.session_state:
    st.session_state["auto_attach_pending"] = False


def load_benchmark_df(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except pd.errors.ParserError:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.reader(f)
            rows = list(reader)
        if not rows:
            return pd.DataFrame()
        header = rows[0]
        normalized = []
        for r in rows[1:]:
            if len(r) == len(header):
                normalized.append(r)
            elif len(r) < len(header):
                normalized.append(r + [""] * (len(header) - len(r)))
            else:
                merged_last = ",".join(r[len(header) - 1 :])
                normalized.append(r[: len(header) - 1] + [merged_last])
        return pd.DataFrame(normalized, columns=header)


def simulate_guarded_stream(prompt: str, context: str, image_report: dict | None):
    """Option A fallback: yields realistic streaming events when local FastAPI/Ollama is unreachable."""
    sentences = []
    if image_report is not None:
        sentences.append(
            (
                f"The uploaded image '{image_report['filename']}' received a heuristic risk score of "
                f"{image_report['risk_score']:.2f} with triage verdict '{image_report['verdict']}'.",
                True,
                0.91,
                "Matches attached Deepfake Image Lab forensics report.",
            )
        )

    if "4092" in prompt or "ticket" in prompt.lower() or "4092" in context:
        sentences.append(
            (
                "Incident ticket #4092 was reported with redacted contact details and is reviewed by Vikram.",
                True,
                0.86,
                "Supported by the provided masked reference context.",
            )
        )
    elif "threshold" in prompt.lower() or "cpu" in prompt.lower():
        sentences.append(
            (
                "The default CPU alert threshold is 85% and edge telemetry is typically sent every 30 seconds.",
                False,
                0.24,
                "Claimed numeric thresholds are not present in the provided reference context.",
            )
        )
    else:
        sentences.append(
            (
                "The requested details were processed against the masked reference context in cloud demo mode.",
                True,
                0.78,
                "Grounded fallback response generated without a live local Ollama backend.",
            )
        )

    start = time.perf_counter()
    first_token_ms = None
    flagged = 0
    check_times = []

    for sent, grounded, overlap, reason in sentences:
        words = sent.split()
        for w in words:
            chunk = w + " "
            if first_token_ms is None:
                first_token_ms = round((time.perf_counter() - start) * 1000, 1)
            yield {"type": "token", "content": chunk}
            time.sleep(0.025)

        t_check = round(14.0 + overlap * 12.0, 1)
        check_times.append(t_check)
        if not grounded:
            flagged += 1

        yield {
            "type": "sentence_verified" if grounded else "guardrail_flag",
            "sentence": sent,
            "grounded": grounded,
            "check_ms": t_check,
            "lexical_overlap": round(overlap, 2),
            "confidence": round(1.0 - overlap, 2) if not grounded else round(overlap, 2),
            "used_llm_verifier": False,
            "reason": reason,
        }

    total_ms = round((time.perf_counter() - start) * 1000, 1)
    avg_check = round(sum(check_times) / len(check_times), 1) if check_times else 0.0
    yield {
        "type": "summary",
        "ttft_ms": first_token_ms or 0.0,
        "total_ms": total_ms,
        "avg_verifier_ms": avg_check,
        "flagged_sentences": flagged,
    }


img_report = st.session_state.get("image_report")
has_img = img_report is not None

st.markdown(
    f"""
    <div class="pipeline-strip">
        <span>Connected Flow:</span>
        <span class="p-step {'active' if has_img else ''}">1. Image Forensics {'(Loaded: ' + html.escape(img_report['filename']) + ')' if has_img else '(Optional)'}</span>
        <span>→</span>
        <span class="p-step active">2. PII Masking</span>
        <span>→</span>
        <span class="p-step active">3. Guardrail Stream &amp; Verifier</span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🎛️ Pipeline Settings")
    api_url = st.text_input("FastAPI Stream URL", value="http://127.0.0.1:8000/stream-guarded")
    model_name = st.text_input("Ollama Model", value="llama3.2")
    mask_inputs_default = st.toggle("Mask PII in inputs", value=True)
    mask_outputs_default = st.toggle("Mask PII in streamed output", value=True)
    attach_img_default = st.toggle("Auto-attach image forensics when loaded", value=True)
    st.markdown("---")
    preset = st.selectbox(
        "Sample Prompt",
        [
            "Summarize the uploaded image's heuristic risk score and verdict, and tell me who reported ticket #4092.",
            "What is the default CPU alert threshold and how often is edge telemetry sent?",
            "Email me at ops.lead@example.com or call +1-555-888-9999 about the alert threshold.",
            "Custom prompt...",
        ],
    )

tab_pipeline, tab_mask, tab_deepfake, tab_bench = st.tabs([
    "🔗 Connected Guardrail Stream",
    "🎭 PII Data Masker",
    "🔬 Deepfake Image Lab",
    "📈 Benchmark Telemetry",
])

with tab_pipeline:
    left_col, right_col = st.columns([1, 1.18], gap="large")

    with left_col:
        st.markdown("#### Context, Image Evidence & Prompt")
        context_input = st.text_area("Base reference context", value=DEFAULT_CONTEXT, height=150)

        default_attach = bool(attach_img_default and has_img)
        if st.session_state.get("auto_attach_pending"):
            default_attach = True
            st.session_state["auto_attach_pending"] = False

        include_image_ctx = st.checkbox(
            "Attach Deepfake Image Lab findings to reference context",
            value=default_attach,
        )
        if include_image_ctx and st.session_state.get("image_report") is not None:
            st.info("📎 Attached: " + format_forensics_context(st.session_state["image_report"]))
        elif include_image_ctx and st.session_state.get("image_report") is None:
            st.caption("No image analyzed yet—upload one in **Deepfake Image Lab** to attach its metrics here.")

        default_q = "" if preset == "Custom prompt..." else preset
        prompt_input = st.text_area("User prompt", value=default_q, height=95, placeholder="Ask a question...")

        c_m1, c_m2 = st.columns(2)
        mask_in = c_m1.checkbox("Mask input PII", value=mask_inputs_default)
        mask_out = c_m2.checkbox("Mask output PII", value=mask_outputs_default)

        run_btn = st.button("⚡ Run Connected Pipeline", type="primary", use_container_width=True)

    with right_col:
        st.markdown("#### Live Guarded Output & Sentence Verdicts")
        stream_box = st.empty()
        stream_box.markdown('<div class="stream-panel"><span style="color:#94a3b8;">Ready to run connected stream...</span></div>', unsafe_allow_html=True)

        kpi_cols = st.columns(4)
        k_ttft = kpi_cols[0].empty()
        k_total = kpi_cols[1].empty()
        k_avg = kpi_cols[2].empty()
        k_flags = kpi_cols[3].empty()
        mask_banner = st.empty()
        mode_banner = st.empty()
        verdicts_box = st.container()

    if run_btn:
        if not prompt_input.strip() or not context_input.strip():
            st.warning("Please provide both reference context and a user prompt.")
        else:
            combined_context = context_input.strip()
            active_report = st.session_state.get("image_report")
            if include_image_ctx and active_report is not None:
                combined_context += "\n" + format_forensics_context(active_report)

            final_prompt = prompt_input.strip()
            findings = []

            if mask_in:
                combined_context, f_ctx = mask_sensitive_text(combined_context)
                final_prompt, f_prm = mask_sensitive_text(final_prompt)
                findings.extend(f_ctx + f_prm)

            raw_tokens = []
            summary = {}
            used_cloud_fallback = False

            def handle_event(event: dict):
                nonlocal summary
                etype = event.get("type")

                if etype == "token":
                    raw_tokens.append(event.get("content", ""))
                    display_text = "".join(raw_tokens)
                    if mask_out:
                        display_text, _ = mask_sensitive_text(display_text)
                    stream_box.markdown(
                        f'<div class="stream-panel">{html.escape(display_text)}<span style="color:#f472b6;font-weight:800;">▌</span></div>',
                        unsafe_allow_html=True,
                    )

                elif etype in ("sentence_verified", "guardrail_flag"):
                    sent_text = event.get("sentence", "")
                    reason_text = event.get("reason", "")
                    if mask_out:
                        sent_text, f_s = mask_sensitive_text(sent_text)
                        reason_text, f_r = mask_sensitive_text(reason_text)
                        findings.extend(f_s + f_r)

                    with verdicts_box:
                        if event.get("grounded"):
                            st.markdown(
                                f'<div class="verdict-ok">✅ <strong>[OK]</strong> '
                                f'<span class="mono">({event.get("check_ms")} ms • overlap={event.get("lexical_overlap")} • llm={event.get("used_llm_verifier")})</span><br>'
                                f'{html.escape(sent_text)}</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                f'<div class="verdict-flag">🚨 <strong>[FLAG]</strong> '
                                f'<span class="mono">({event.get("check_ms")} ms • conf={event.get("confidence")} • llm={event.get("used_llm_verifier")})</span><br>'
                                f'<strong>Claim:</strong> {html.escape(sent_text)}<br>'
                                f'<strong>Reason:</strong> {html.escape(reason_text)}</div>',
                                unsafe_allow_html=True,
                            )

                elif etype == "summary":
                    summary = event

            try:
                with httpx.Client(timeout=8.0) as client:
                    with client.stream(
                        "POST",
                        api_url,
                        json={
                            "prompt": final_prompt,
                            "context": combined_context,
                            "model": model_name.strip(),
                        },
                    ) as resp:
                        resp.raise_for_status()
                        for line in resp.iter_lines():
                            if not line:
                                continue
                            handle_event(json.loads(line))
            except Exception:
                # Option A fallback for Streamlit Cloud when local FastAPI/Ollama is unreachable
                used_cloud_fallback = True
                for event in simulate_guarded_stream(final_prompt, combined_context, active_report if include_image_ctx else None):
                    handle_event(event)

            final_text = "".join(raw_tokens)
            if mask_out:
                final_text, f_final = mask_sensitive_text(final_text)
                findings.extend(f_final)

            stream_box.markdown(f'<div class="stream-panel">{html.escape(final_text)}</div>', unsafe_allow_html=True)

            if findings:
                unique_pairs = sorted({f"{x['type']} → {x['masked_as']}" for x in findings})
                mask_banner.info(f"🎭 Masked {len(findings)} PII token(s): " + ", ".join(unique_pairs))
            if used_cloud_fallback:
                mode_banner.caption(
                    f"ℹ️ Running in **Cloud Demo Mode** because `{api_url}` is unreachable in this environment. "
                    "Image forensics, PII masking, and benchmark telemetry are running live."
                )
            if summary:
                k_ttft.metric("⚡ TTFT", f"{summary.get('ttft_ms')} ms")
                k_total.metric("⏱️ Total", f"{summary.get('total_ms')} ms")
                k_avg.metric("🔎 Avg Check", f"{summary.get('avg_verifier_ms')} ms")
                k_flags.metric("🚩 Flags", f"{summary.get('flagged_sentences', 0)}")

with tab_mask:
    st.markdown("#### Sensitive Data & PII Redaction Lab")
    sample_pii = (
        "Contact priya.sharma@acme-cloud.io or +91 98401 22334. "
        "Staging IP is 10.24.18.92, key sk-demo1234567890abcdef, ID 4111-2222-3333-4444."
    )
    raw_pii_text = st.text_area("Text to scan & redact", value=sample_pii, height=120)
    if st.button("🛡️ Mask Sensitive Data", type="primary"):
        masked_out, findings = mask_sensitive_text(raw_pii_text)
        st.markdown("**Masked Output**")
        st.markdown(f'<div class="masked-box">{html.escape(masked_out)}</div>', unsafe_allow_html=True)
        if findings:
            st.dataframe(pd.DataFrame(findings), use_container_width=True)

with tab_deepfake:
    st.markdown("#### Deepfake & Image Manipulation Inspector (Feeds Guardrail Context)")
    uploaded_img = st.file_uploader("Upload an image (PNG, JPG, WEBP)", type=["png", "jpg", "jpeg", "webp"])
    if uploaded_img is not None:
        img_bytes = uploaded_img.getvalue()
        report = analyze_image_deepfake_heuristics(img_bytes, filename=uploaded_img.name)
        st.session_state["image_report"] = report
        if attach_img_default:
            st.session_state["auto_attach_pending"] = True

        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            st.markdown("**Original Image**")
            st.image(img_bytes, use_container_width=True)
        with c2:
            st.markdown("**Error Level Analysis (ELA) Map**")
            st.image(report["ela_png_bytes"], use_container_width=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🎯 Risk Score", f"{report['risk_score']:.2f}")
        m2.metric("🧭 Triage Verdict", report["verdict"])
        m3.metric("📊 p95 ELA Diff", f"{report['p95_ela']}")
        m4.metric("🌊 HF Residual", f"{report['hf_residual']}")

        st.success("Saved to session! Switch to **Connected Guardrail Stream** to ground questions or test claims against this image report.")
        for s in report["signals"]:
            st.write(f"• {s}")

with tab_bench:
    st.markdown("#### Logged Benchmark Results (`benchmark_results.csv`)")
    csv_path = Path(__file__).resolve().parent / "benchmark_results.csv"
    if csv_path.exists():
        df = load_benchmark_df(csv_path)
        st.dataframe(df.tail(25), use_container_width=True)
    else:
        st.info("Run `python benchmark_run.py` to generate `benchmark_results.csv`.")