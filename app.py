import os
import re

import streamlit as st
from dotenv import load_dotenv

import chat_engine
import vector_store
from pdf_processor import process_pdf

load_dotenv()

st.set_page_config(
    page_title="Smart Document Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
    }

    /* User messages left, assistant messages right */
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        flex-direction: row !important;
        margin-right: auto !important;
        margin-left: 0 !important;
        background-color: #1a1f2e;
    }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        flex-direction: row-reverse !important;
        margin-left: auto !important;
        margin-right: 0 !important;
        background-color: #1e293b;
    }

    [data-testid="stChatMessage"] {
        max-width: 75%;
        border: 1px solid #2d3748;
        border-radius: 0.75rem;
    }

    /* Dark-themed chat input — remove red/error border */
    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] [data-baseweb="textarea"] {
        border-color: #31333f !important;
        background-color: #262730 !important;
    }

    [data-testid="stChatInput"] {
        border: 1px solid #31333f !important;
        border-radius: 0.75rem;
    }

    [data-testid="stChatInput"]:focus-within,
    [data-testid="stChatInput"] [data-baseweb="textarea"]:focus-within {
        border-color: #4b5563 !important;
        box-shadow: none !important;
        outline: none !important;
    }

    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] [data-baseweb="textarea"] textarea {
        color: #fafafa !important;
        background-color: #262730 !important;
        border: none !important;
        box-shadow: none !important;
        caret-color: #fafafa;
    }

    [data-testid="stChatInput"] textarea:focus,
    [data-testid="stChatInput"] [data-baseweb="textarea"]:focus-within textarea {
        border: none !important;
        box-shadow: none !important;
        outline: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    defaults = {
        "messages": [],
        "pdf_filename": None,
        "page_count": 0,
        "chunk_count": 0,
        "pdf_ready": False,
        "last_upload_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def handle_pdf_upload(uploaded_file) -> None:
    upload_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.last_upload_id == upload_id:
        return

    with st.spinner("Processing PDF and building embeddings..."):
        pdf_bytes = uploaded_file.read()
        vector_store.clear_store()
        chat_engine.clear_history()
        st.session_state.messages = []

        page_count, chunks = process_pdf(pdf_bytes)
        vector_store.store_chunks(chunks)

        st.session_state.pdf_filename = uploaded_file.name
        st.session_state.page_count = page_count
        st.session_state.chunk_count = len(chunks)
        st.session_state.pdf_ready = True
        st.session_state.last_upload_id = upload_id


def render_sidebar() -> None:
    with st.sidebar:
        st.title("📄 Smart Document Assistant")
        st.caption("Ask questions about your PDF using RAG")

        uploaded_file = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            help="Upload a document to start chatting",
        )

        if uploaded_file is not None:
            handle_pdf_upload(uploaded_file)

        if st.session_state.pdf_ready:
            st.divider()
            st.markdown("**Document info**")
            st.write(f"**File:** {st.session_state.pdf_filename}")
            st.write(f"**Pages:** {st.session_state.page_count}")
            st.write(f"**Chunks:** {st.session_state.chunk_count}")

        st.divider()

        if st.button("Clear conversation", use_container_width=True):
            chat_engine.clear_history()
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.markdown("**Tips**")
        st.markdown(
            """
            Try asking:
            - Summarize key findings
            - Any abnormal values?
            """
        )

        if not os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY") == "your_groq_api_key_here":
            st.warning("Set `GROQ_API_KEY` in `.env` to enable chat.")


def format_ai_response(text: str) -> str:
    """Put each finding on its own line with a blank line between points."""
    text = text.strip()
    if not text:
        return text

    parts = re.split(r"(?=(?:\n|^)(?:\d+\.|[-*•])\s)", text)
    parts = [part.strip() for part in parts if part.strip()]
    if len(parts) > 1:
        return "\n\n".join(parts)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) > 1:
        return "\n\n".join(lines)

    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    if len(sentences) > 1:
        return "\n\n".join(sentence.strip() for sentence in sentences)

    return text


def render_message_content(role: str, content: str) -> None:
    if role == "assistant":
        st.markdown(format_ai_response(content))
    else:
        st.markdown(content)


def render_chat_message(message: dict) -> None:
    role = message["role"]
    with st.chat_message(role, width="content"):
        render_message_content(role, message["content"])


def render_chat_history() -> None:
    for message in st.session_state.messages:
        render_chat_message(message)


def handle_user_question(prompt: str) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user", width="content"):
        render_message_content("user", prompt)

    with st.chat_message("assistant", width="content"):
        with st.spinner("Thinking..."):
            try:
                chunks = vector_store.search_similar(prompt, top_k=3)
                answer, _ = chat_engine.ask(prompt, chunks)
            except ValueError as exc:
                answer = str(exc)
            except Exception as exc:
                answer = f"Sorry, something went wrong: {exc}"

        render_message_content("assistant", answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )


def main() -> None:
    init_session_state()
    render_sidebar()

    st.header("Chat with your document")

    if not st.session_state.pdf_ready:
        st.info("Upload a PDF in the sidebar to get started.")
    else:
        render_chat_history()

        if prompt := st.chat_input("Ask a question about your document..."):
            if not st.session_state.pdf_ready:
                st.warning("Please upload a PDF first.")
            elif not os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY") == "your_groq_api_key_here":
                st.error("Set your `GROQ_API_KEY` in the `.env` file.")
            else:
                handle_user_question(prompt)


if __name__ == "__main__":
    main()
