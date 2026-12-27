
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

st.set_page_config(
    page_title="SupportAI | Customer Support",
    page_icon="🤖",
    layout="wide"
)

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Adapter will be downloaded from your public Hugging Face model repository.
ADAPTER_REPO = "ar3sha-ai/fine-tuned-llm-on-custom-data"

SYSTEM_PROMPT = """
You are a professional e-commerce customer support assistant.
Be polite, helpful, accurate and concise.
Never invent order details, refund approvals or delivery promises.
Never ask for passwords or OTPs.
"""

st.markdown("""

<style>
.stApp {
    background: #f5f7fb;
    color: #1f2937;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
}

/* Chat message cards */
[data-testid="stChatMessage"] {
    background: #ffffff !important;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 14px;
    color: #1f2937 !important;
}

/* Force readable chat text */
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] div,
[data-testid="stChatMessage"] span,
[data-testid="stChatMessage"] li {
    color: #1f2937 !important;
}

/* Chat input */
[data-testid="stChatInput"] textarea {
    color: #1f2937 !important;
    background: #ffffff !important;
    -webkit-text-fill-color: #1f2937 !important;
}

[data-testid="stChatInput"] {
    border-radius: 14px;
}

/* Headings and normal text */
.stMarkdown, .stMarkdown p {
    color: #1f2937;
}

/* Example prompt buttons */
.stButton button {
    background: #172554;
    color: #ffffff;
    border: none;
    border-radius: 12px;
    font-weight: 600;
}

.stButton button:hover {
    background: #2563eb;
    color: #ffffff;
}
</style>

""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model = PeftModel.from_pretrained(base, ADAPTER_REPO)
    model.eval()

    return tokenizer, model

st.markdown("""
<div class="hero">
    <h1>🤖 SupportAI</h1>
    <p>Your intelligent e-commerce customer support assistant</p>
    <p>Orders · Refunds · Payments · Delivery</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("⚙️ About SupportAI")
    st.write("Fine-tuned language model")
    st.divider()
    st.write("**Base model**")
    st.caption("Qwen2.5-0.5B-Instruct")
    st.write("**Fine-tuning**")
    st.caption("LoRA / PEFT")
    st.write("**Dataset**")
    st.caption("120 custom examples")
    st.divider()
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

st.subheader("How can I help you today?")
st.caption("Ask a question about your e-commerce order or customer support issue.")

examples = [
    "My order is delayed. What should I do?",
    "I received a damaged product.",
    "I want to cancel my order.",
    "My payment was deducted but the order failed."
]

cols = st.columns(2)
for i, example in enumerate(examples):
    if cols[i % 2].button(example, use_container_width=True):
        st.session_state.pending_prompt = example

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Type your question here...")

if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("SupportAI is thinking..."):
            try:
                tokenizer, model = load_model()

                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT}
                ]

                messages.extend(st.session_state.messages[-8:])

                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )

                inputs = tokenizer(
                    text,
                    return_tensors="pt"
                )

                with torch.no_grad():
                    output = model.generate(
                        **inputs,
                        max_new_tokens=120,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id
                    )

                response = tokenizer.decode(
                    output[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )

                st.markdown(response)

                st.session_state.messages.append(
                    {"role": "assistant", "content": response}
                )

            except Exception as e:
                st.error(f"Model loading failed: {e}")
