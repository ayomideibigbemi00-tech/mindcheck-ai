import json
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="MindCheck AI | Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_DIR = Path(__file__).resolve().parent / "trained_distilbert"
CHUNK_MAX_LEN = 512  # DistilBERT's full 512-token window

# ==========================================
# 2. CUSTOM DASHBOARD DESIGN
# ==========================================
st.markdown("""
<style>
.stApp { background-color: #F4F7FB; color: #172B46; }
[data-testid="stMain"] { color: #172B46; }
[data-testid="stMain"] p, [data-testid="stMain"] label, [data-testid="stMain"] .stMarkdown { color: #475569; }
[data-testid="stSidebar"] { background-color: #14243B; }
[data-testid="stSidebar"] * { color: white; }
.main-title { color: #172B46; font-size: 34px; font-weight: 750; margin-bottom: 5px; }
.subtitle { color: #64748B !important; font-size: 15px; margin-bottom: 25px; }
.section-title { color: #172B46; font-size: 21px; font-weight: 700; }
[data-testid="stTextArea"] textarea {
    background-color: #FFFFFF !important; color: #172B46 !important;
    border: 1px solid #CBD5E1 !important; border-radius: 12px;
}
[data-testid="stTextArea"] textarea::placeholder { color: #94A3B8 !important; opacity: 1 !important; }
[data-testid="stTextArea"] label { color: #334155 !important; font-weight: 600; }
.stButton button { color: #FFFFFF !important; border-radius: 10px; }
.stButton button[kind="primary"] { background-color: #245B9B !important; border: none !important; }
.stButton button[kind="secondary"] { background-color: #14243B !important; border: none !important; }
.stButton button p, .stButton button span { color: #FFFFFF !important; }
.result-card {
    background-color: white; border: 1px solid #E2E8F0;
    border-radius: 15px; padding: 22px; margin-bottom: 10px;
}
.result-label { color: #64748B; font-size: 14px; font-weight: 600; }
.result-score { color: #172B46; font-size: 32px; font-weight: 750; margin-top: 8px; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("# 🧠 MindCheck AI")
    st.caption("DISTILBERT TEXT CLASSIFIER")
    st.divider()

    page = st.radio("NAVIGATION", ["Dashboard", "About the Model"])
    st.divider()

    st.markdown("### Project Overview")
    st.write("**Project:**")
    st.caption("Detecting early signs of depression and anxiety in text using Transformer models.")
    st.write("**Architecture:**")
    st.caption("Fine-tuned DistilBERT (512-Token Chunking)")
    st.write("**Framework:**")
    st.caption("PyTorch + Hugging Face + Streamlit")
    st.divider()
    st.caption("AI/ML Educational Project")

# ==========================================
# 4. LOAD FINE-TUNED DISTILBERT (CPU-SAFE)
# ==========================================
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to("cpu")  # Fast CPU inference so it works on any laptop
    model.eval()

    meta_path = MODEL_DIR / "metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        threshold = meta.get("threshold", 0.5)
    else:
        threshold = 0.5

    return model, tokenizer, threshold


def predict_long_text(text: str, model, tokenizer, chunk_max_len: int = CHUNK_MAX_LEN):
    """
    Analyse text of any length using 512-token windows.
    - Texts <= 510 content tokens run in a single fast pass (no unnecessary padding).
    - Texts > 510 content tokens are split into overlapping 512-token chunks.
    """
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    content_len = chunk_max_len - 2  # Reserve space for [CLS] and [SEP]
    stride = content_len // 2        # 255-token stride (50% overlap)

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    if len(token_ids) <= content_len:
        ids = [cls_id] + token_ids + [sep_id]
        mask = [1] * len(ids)
        input_ids_tensor = torch.tensor([ids], dtype=torch.long)
        attention_mask_tensor = torch.tensor([mask], dtype=torch.long)
        num_chunks = 1
    else:
        chunks = []
        for start in range(0, len(token_ids), stride):
            chunk = token_ids[start : start + content_len]
            chunks.append(chunk)
            if start + content_len >= len(token_ids):
                break

        input_ids_list = []
        attention_mask_list = []
        for chunk in chunks:
            ids = [cls_id] + chunk + [sep_id]
            mask = [1] * len(ids)
            pad_len = chunk_max_len - len(ids)
            if pad_len > 0:
                ids += [pad_id] * pad_len
                mask += [0] * pad_len
            input_ids_list.append(ids)
            attention_mask_list.append(mask)

        input_ids_tensor = torch.tensor(input_ids_list, dtype=torch.long)
        attention_mask_tensor = torch.tensor(attention_mask_list, dtype=torch.long)
        num_chunks = len(chunks)

    with torch.inference_mode():
        logits = model(
            input_ids=input_ids_tensor,
            attention_mask=attention_mask_tensor,
        ).logits
        chunk_scores = torch.sigmoid(logits)  # shape: (num_chunks, 2)

    if num_chunks == 1:
        dep_score = chunk_scores[0][0].item()
        anx_score = chunk_scores[0][1].item()
    else:
        # Blend peak signal (60%) and average signal (40%) so a warning sign
        # in one section isn't diluted by neutral sections around it.
        max_scores = chunk_scores.max(dim=0).values
        mean_scores = chunk_scores.mean(dim=0)
        blended = 0.6 * max_scores + 0.4 * mean_scores
        dep_score = blended[0].item()
        anx_score = blended[1].item()

    return dep_score, anx_score, num_chunks


try:
    model, tokenizer, threshold = load_model()
    model_loaded = True
except Exception as error:
    model_loaded = False
    threshold = 0.5
    st.error(
        f"Could not load the fine-tuned DistilBERT model from '{MODEL_DIR.name}/'. "
        "Run train_distilbert.py first or make sure the folder is in the same directory."
    )
    st.exception(error)

# ==========================================
# 5. SESSION STATE
# ==========================================
def clear_analysis():
    st.session_state["sample_text"] = ""
    st.session_state["analysis_result"] = None


if "analysis_result" not in st.session_state:
    st.session_state["analysis_result"] = None

# ==========================================
# 6. DASHBOARD PAGE
# ==========================================
if page == "Dashboard":
    st.markdown('<div class="main-title">AI Analysis Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Paste a post, journal entry, or long piece of writing below to estimate emotional state signals.</div>',
        unsafe_allow_html=True,
    )

    if model_loaded:
        st.success("DistilBERT model loaded and ready (512-token sliding-window chunking).")

    st.markdown('<div class="section-title">Text Analysis Workspace</div>', unsafe_allow_html=True)

    user_text = st.text_area(
        "Enter text to analyse",
        placeholder="Paste a social media post, journal entry, or long piece of writing here...",
        height=180,
        key="sample_text",
    )

    if model_loaded and user_text.strip():
        token_count = len(tokenizer.encode(user_text, add_special_tokens=False))
        content_len = CHUNK_MAX_LEN - 2
        if token_count <= content_len:
            st.caption(f"Token length: {token_count} / {CHUNK_MAX_LEN} tokens (single window)")
        else:
            stride = content_len // 2
            est_chunks = ((token_count - content_len - 1) // stride) + 2
            st.caption(
                f"Token length: {token_count} tokens — will be analysed across "
                f"{est_chunks} overlapping 512-token chunks (no text cut off)."
            )
    else:
        st.caption(f"Token length: 0 / {CHUNK_MAX_LEN} tokens")

    col1, col2 = st.columns([3, 1])
    with col1:
        analyse = st.button(
            "🔍 Analyse Text",
            use_container_width=True,
            type="primary",
            disabled=not model_loaded,
        )
    with col2:
        st.button("↻ Clear", use_container_width=True, on_click=clear_analysis)

    if analyse:
        if not user_text.strip():
            st.warning("Please enter some text before analysing.")
        else:
            try:
                dep_score, anx_score, num_chunks = predict_long_text(
                    user_text, model, tokenizer, CHUNK_MAX_LEN
                )

                st.session_state["analysis_result"] = {
                    "depression": dep_score,
                    "anxiety": anx_score,
                    "depression_selected": dep_score >= threshold,
                    "anxiety_selected": anx_score >= threshold,
                    "num_chunks": num_chunks,
                }
            except Exception as error:
                st.error("An error occurred during analysis.")
                st.exception(error)

    result = st.session_state["analysis_result"]
    if result is not None:
        st.divider()
        st.markdown('<div class="section-title">Analysis Results</div>', unsafe_allow_html=True)
        if result["num_chunks"] > 1:
            st.caption(
                f"Aggregated confidence scores across {result['num_chunks']} overlapping 512-token chunks."
            )
        else:
            st.caption("Independent confidence scores from multi-label sigmoid classification.")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                '<div class="result-card">'
                '<div class="result-label">🧠 DEPRESSION-RELATED SIGNAL</div>'
                f'<div class="result-score">{result["depression"] * 100:.2f}%</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.progress(result["depression"])
            if result["depression_selected"]:
                st.warning("Signal detected above threshold")
            else:
                st.success("Below threshold")

        with col2:
            st.markdown(
                '<div class="result-card">'
                '<div class="result-label">📊 ANXIETY-RELATED SIGNAL</div>'
                f'<div class="result-score">{result["anxiety"] * 100:.2f}%</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.progress(result["anxiety"])
            if result["anxiety_selected"]:
                st.warning("Signal detected above threshold")
            else:
                st.success("Below threshold")

        st.caption(f"Model decision threshold: {threshold:.2f}")

        st.divider()
        st.markdown("### Classification Summary")
        st.write(
            "Depression-related pattern: "
            + ("Detected" if result["depression_selected"] else "Not detected")
        )
        st.write(
            "Anxiety-related pattern: "
            + ("Detected" if result["anxiety_selected"] else "Not detected")
        )

# ==========================================
# 7. ABOUT THE MODEL PAGE
# ==========================================
elif page == "About the Model":
    st.markdown('<div class="main-title">About the AI Model</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">How fine-tuned DistilBERT analyses emotional signals in text of any length.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Model Architecture")
    st.write(
        "This tool uses **DistilBERT** (`distilbert-base-uncased`), a lightweight "
        "pretrained Transformer encoder fine-tuned for multi-label classification "
        "of depression and anxiety signals."
    )

    with st.expander("1. Subword Tokenization & 512-Token Chunking", expanded=True):
        st.write(
            "Input text is split into WordPiece subword tokens. Texts up to 512 tokens "
            "are analysed in a single pass; longer writing is automatically split into "
            "overlapping 512-token windows so nothing is ever cut off."
        )
    with st.expander("2. Bidirectional Self-Attention"):
        st.write(
            "Six Transformer encoder layers read each window in both directions "
            "simultaneously, capturing tone, negation, and subtle phrasing."
        )
    with st.expander("3. Multi-Label Classification"):
        st.write(
            "Two independent sigmoid outputs estimate confidence scores for depression "
            "and anxiety separately, so overlapping emotional states can both be detected."
        )

    st.divider()
    st.markdown("### Technical Specifications")
    st.write("**Base model:** `distilbert-base-uncased` (~66M parameters)")
    st.write("**Encoder layers:** 6 | **Attention heads:** 12 | **Hidden size:** 768")
    st.write("**Window size:** 512 tokens (unlimited total length via 50% overlap)")

# ==========================================
# 8. RESPONSIBLE USE DISCLAIMER
# ==========================================
st.divider()
st.markdown("### ⚠️ Responsible Use")
st.info(
    "This application is an AI/ML screening prototype and is **not** a clinical "
    "diagnostic tool. Confidence scores reflect text patterns learned from training "
    "data and should never replace professional mental health advice. If you or "
    "someone you know is struggling, please reach out to a qualified professional "
    "or a local mental health helpline."
)
st.caption("MindCheck AI | Transformer-Based Text Analysis Prototype")
