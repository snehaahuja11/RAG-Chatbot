import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📄",
    layout="centered",
)

st.markdown(
    """
    <style>
      .block-container {max-width: 900px; padding-top: 2rem; padding-bottom: 6rem;}
      .upload-card {
        border: 1.5px dashed #9ca3af;
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        background: #fafbff;
        margin: 1rem 0 1.5rem 0;
      }
      .muted {color: #6b7280; font-size: .95rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "documents" not in st.session_state:
    st.session_state.documents = []


def load_documents():
    response = requests.get(f"{API_BASE}/documents", timeout=15)
    response.raise_for_status()
    st.session_state.documents = response.json()


st.title("📄 Chat with your PDFs")
st.write("Upload your documents and ask questions. Answers are generated locally using RAG.")

# Top section: document upload
st.markdown('<div class="upload-card">', unsafe_allow_html=True)
st.subheader("📤 Upload your documents here")
st.caption("Choose one or more PDF files to add them to your knowledge base.")

pdf_files = st.file_uploader(
    "Drag and drop PDFs here, or browse files",
    type=["pdf"],
    accept_multiple_files=True,
    label_visibility="collapsed",
)

if st.button("Upload documents", type="primary", use_container_width=True):
    if not pdf_files:
        st.warning("Please choose at least one PDF.")
    else:
        all_uploaded = True
        for pdf in pdf_files:
            try:
                with st.spinner(f"Uploading and processing {pdf.name}..."):
                    result = requests.post(
                        f"{API_BASE}/documents/upload",
                        files={"file": (pdf.name, pdf.getvalue(), "application/pdf")},
                        timeout=600,
                    )
                    result.raise_for_status()
                    details = result.json()
                st.success(
                    f"{details['filename']} uploaded successfully "
                    f"({details['pages']} pages, {details['chunks']} text chunks)."
                )
            except requests.RequestException as exc:
                all_uploaded = False
                detail = ""
                if getattr(exc, "response", None) is not None:
                    try:
                        detail = exc.response.json().get("detail", "")
                    except ValueError:
                        detail = exc.response.text
                st.error(f"Could not upload {pdf.name}: {detail or exc}")

        try:
            load_documents()
        except requests.RequestException:
            st.error("Could not refresh the document list. Check that FastAPI is running.")
        if all_uploaded:
            st.session_state.messages = []

st.markdown("</div>", unsafe_allow_html=True)

# Show uploaded document names without adding a complicated dashboard.
try:
    load_documents()
except requests.RequestException:
    st.error("Backend is not reachable. Start FastAPI in a separate terminal.")
    st.stop()

if st.session_state.documents:
    with st.expander(f"Uploaded documents ({len(st.session_state.documents)})", expanded=True):
        for doc in st.session_state.documents:
            st.write(f"📎 **{doc['filename']}** · {doc['pages']} pages")
else:
    st.info("Your uploaded PDF documents will appear here.")

st.divider()
st.subheader("💬 Ask questions")
st.caption("Ask anything about your uploaded PDFs. The chatbot searches the documents before answering.")

# Previous messages appear in the conversation area.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(
                        f"**{source['filename']} · Page {source['page']}**"
                    )
                    st.caption(source["chunk"])

if not st.session_state.documents:
    st.caption("Upload at least one PDF above to enable chat.")

# Streamlit places this question box at the bottom of the page.
question = st.chat_input(
    "Type your question here and press Enter...",
    disabled=not bool(st.session_state.documents),
)

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your PDFs and generating an answer..."):
                response = requests.post(
                    f"{API_BASE}/chat",
                    json={
                        "question": question,
                        "document_id": None,
                        "top_k": 5,
                    },
                    timeout=300,
                )
                response.raise_for_status()
                result = response.json()

            answer = result["answer"]
            sources = result.get("sources", [])
            st.markdown(answer)

            if sources:
                with st.expander("Sources"):
                    for source in sources:
                        st.markdown(
                            f"**{source['filename']} · Page {source['page']}**"
                        )
                        st.caption(source["chunk"])

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )

        except requests.RequestException as exc:
            detail = ""
            if getattr(exc, "response", None) is not None:
                try:
                    detail = exc.response.json().get("detail", "")
                except ValueError:
                    detail = exc.response.text
            error_text = f"Could not generate an answer: {detail or exc}"
            st.error(error_text)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_text}
            )
