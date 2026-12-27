
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="SupportAI | Customer Support",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_REPO = "ar3sha-ai/fine-tuned-llm-on-custom-data"

SYSTEM_PROMPT = """
You are a professional e-commerce customer support assistant.
Be polite, helpful, accurate, and concise.
Never invent order details, refund approvals, or delivery promises.
Protect customer privacy. Never request passwords or OTPs.
"""

# ---------------- COMPLETE UI STYLING ----------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background: #f4f7fc;
    color: #172033;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Main headings */
h1, h2, h3, p, label {
    color: #172033;
}

/* Hero section */
.hero {
    background: linear-gradient(120deg, #101a38, #2456a6);
    padding: 30px;
    border-radius: 20px;
    color: white !important;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(20,40,90,0.12);
}

.hero h1 {
    color: #ffffff !important;
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #dbeafe !important;
    font-size: 15px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #171b2e !important;
}

[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: #f8fafc !important;
}

/* Sidebar buttons */
[data-testid="stSidebar"] button {
    background: #243b75 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
}

/* Chat message cards */
[data-testid="stChatMessage"] {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 16px !important;
    padding: 15px !important;
    margin-bottom: 12px !important;
    box-shadow: 0 3px 10px rgba(0,0,0,0.025);
}

/* Chat message text */
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] span,
[data-testid="stChatMessage"] div {
    color: #172033 !important;
}

/* Chat input */
[data-testid="stChatInput"] textarea {
    background: #ffffff !important;
    color: #172033 !important;
    -webkit-text-fill-color: #172033 !important;
    border-radius: 12px !important;
}

/* Example prompt buttons */
.stButton button {
    background: #192b59 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    min-height: 48px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton button p {
    color: #ffffff !important;
}

.stButton button:hover {
    background: #315db5 !important;
    border: none !important;
}

/* Divider */
hr {
    border-color: #374151;
}

/* Caption */
.stCaption, [data-testid="stCaptionContainer"] {
    color: #64748b !important;
}

/* Spinner */
.stSpinner p {
    color: #172033 !important;
}

</style>
""", unsafe_allow_html=True)


# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_REPO
    )

    model.eval()

    return tokenizer, model


# ---------------- HERO ----------------

st.markdown("""
<div class="hero">
    <h1>🤖 SupportAI</h1>
    <p>Your intelligent e-commerce customer support assistant.</p>
    <p>Orders · Refunds · Payments · Delivery</p>
</div>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("# 🤖 SupportAI")
    st.markdown("### Your AI Support Assistant")

    st.divider()

    st.markdown("### 🧠 Model Information")
    st.write("**Base Model**")
    st.caption("Qwen2.5-0.5B-Instruct")

    st.write("**Fine-tuning**")
    st.caption("LoRA / PEFT")

    st.write("**Training Dataset**")
    st.caption("120 custom examples")

    st.divider()

    st.markdown("### 💬 Support Topics")
    st.write("📦 Order Tracking")
    st.write("💰 Refund Assistance")
    st.write("💳 Payment Issues")
    st.write("🚚 Delivery Support")

    st.divider()

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("Experimental AI project")
    st.caption("Built with Python, PyTorch & LoRA")


# ---------------- CHAT AREA ----------------

st.markdown("## How can I help you today?")
st.caption("Ask a question about your e-commerce order or customer support issue.")

if "messages" not in st.session_state:
    st.session_state.messages = []

examples = [
    "My order is delayed. What should I do?",
    "I received a damaged product.",
    "I want to cancel my order.",
    "My payment was deducted but the order failed."
]

col1, col2 = st.columns(2)

if col1.button(examples[0], use_container_width=True):
    st.session_state.pending_prompt = examples[0]

if col2.button(examples[1], use_container_width=True):
    st.session_state.pending_prompt = examples[1]

if col1.button(examples[2], use_container_width=True):
    st.session_state.pending_prompt = examples[2]

if col2.button(examples[3], use_container_width=True):
    st.session_state.pending_prompt = examples[3]


# Display conversation history

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ---------------- USER INPUT ----------------

prompt = st.chat_input("✍️ Type your question here...")

if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")


# ---------------- GENERATE RESPONSE ----------------

if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("🤖 SupportAI is thinking..."):

            try:

                tokenizer, model = load_model()

                messages = [
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    }
                ]

                messages.extend(
                    st.session_state.messages[-8:]
                )

                formatted_prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )

                inputs = tokenizer(
                    formatted_prompt,
                    return_tensors="pt"
                )

                with torch.no_grad():

                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=120,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id
                    )

                response = tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )

                st.markdown(response)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })

            except Exception as error:

                st.error(
                    f"Unable to generate response: {error}"
                )
