import uuid
import logging
import streamlit as st
from src.ui.components import render_sidebar, render_chat_history, render_followup_suggestions
from src.services.document_processor import DocumentProcessor
from src.database.chroma_client import ChromaDBClient
from src.database.sqlite_client import SQLiteClient
from src.services.gemini_service import GeminiService
from src.config_theme import get_theme, get_theme_css

st.set_page_config(page_title="AI Knowledge Hub", page_icon="🧠", layout="wide")

logger = logging.getLogger(__name__)

# Apply theme CSS
theme = get_theme()
st.markdown(get_theme_css(theme), unsafe_allow_html=True)

@st.cache_resource
def init_services():
    return ChromaDBClient(), SQLiteClient(), GeminiService()

db_client, sql_client, gemini_service = init_services()

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "next_query" not in st.session_state:
    st.session_state.next_query = None

def main():
    st.title("🧠 AI Knowledge Hub")
    st.caption("End-to-End RAG Workflow with Streaming & Multi-Doc Support")
    
    # 1. Document Ingestion (Multi-file support)
    uploaded_files = render_sidebar(db_client, sql_client)
    
    if uploaded_files:
        for filename, file_bytes in uploaded_files:
            if f"embedded_{filename}" not in st.session_state:
                with st.spinner(f"Processing and embedding {filename}..."):
                    try:
                        raw_text = DocumentProcessor.extract_text(file_bytes)
                        if raw_text:
                            chunks = DocumentProcessor.chunk_text(raw_text)
                            db_client.add_documents(chunks, filename)
                            st.session_state[f"embedded_{filename}"] = True
                            st.sidebar.success(f"✅ {filename} added to Knowledge Base!")
                    except Exception as e:
                        logger.error(f"Failed to process {filename}: {str(e)}")
                        st.sidebar.error(f"Failed to process {filename}")

    # 2. Load Chat History
    try:
        chat_history = sql_client.get_history(st.session_state.session_id)
    except Exception as e:
        logger.error(f"Failed to load chat history: {str(e)}")
        st.warning("Could not load previous chat history; starting fresh.")
        chat_history = []
    render_chat_history(chat_history, ai_avatar="🤖", user_avatar="👤")

    # 3. Chat Interface & Pipeline
    user_query = st.session_state.next_query or st.chat_input("Ask a question about your documents...")
    
    if user_query:
        # Clear next_query after using it
        st.session_state.next_query = None
        
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_query)
        sql_client.save_message(st.session_state.session_id, "user", user_query)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Searching documents and analyzing..."):
                try:
                    # A. Retrieve semantic matches
                    search_results = db_client.semantic_search(user_query, n_results=3)

                    # Extract documents and metadata safely
                    docs = search_results.get("documents", [])
                    metas = search_results.get("metadatas", [])

                    # ChromaDB returns nested lists (one list per query). Flatten safely.
                    if docs and isinstance(docs, list) and len(docs) > 0 and isinstance(docs[0], list):
                        retrieved_chunks = docs[0]
                    else:
                        retrieved_chunks = docs if docs else []

                    if metas and isinstance(metas, list) and len(metas) > 0 and isinstance(metas[0], list):
                        raw_metadatas = metas[0]
                    else:
                        raw_metadatas = metas if metas else []

                    citations = []
                    for chunk, meta in zip(retrieved_chunks, raw_metadatas):
                        # Drill down if metadata wrapped in lists
                        while isinstance(meta, list):
                            meta = meta[0] if len(meta) > 0 else {}
                        if not isinstance(meta, dict):
                            meta = {}
                        citations.append({
                            "filename": meta.get("filename", "Unknown Document"),
                            "chunk_index": meta.get("chunk_index", "N/A"),
                            "text": str(chunk)
                        })

                    # B. Generate response with streaming
                    if retrieved_chunks:
                        try:
                            response_container = st.empty()
                            full_response = ""
                            model_notice_shown = False
                            
                            for word in gemini_service.stream_rag_response(user_query, retrieved_chunks):
                                if not model_notice_shown and "Using fallback model" in word:
                                    st.info("🔁 Switched to a fallback model because the primary model hit its limit.")
                                    model_notice_shown = True
                                full_response += word
                                response_container.markdown(full_response)
                            
                            ai_response = full_response
                        except Exception as e:
                            ai_response = "The AI could not generate a response right now. Please try again in a moment."
                            logger.error(f"Generation error: {str(e)}")
                            st.error(f"Generation error: {str(e)}")
                            if getattr(gemini_service, "last_wait_seconds", None):
                                wait_text = gemini_service._format_wait_time(gemini_service.last_wait_seconds)
                                st.markdown(
                                    f"<div style='font-size:0.78rem; color:#8a6d3b; background:#fff8d6; border-radius:999px; padding:2px 8px; display:inline-block; margin-bottom:0.35rem;'>⏳ Reset in {wait_text}</div>",
                                    unsafe_allow_html=True,
                                )
                            st.markdown(ai_response)
                    else:
                        ai_response = "I don't have any relevant documents uploaded to answer that yet."
                        st.markdown(ai_response)

                    # Show tiny quota badge near the assistant message when needed
                    if retrieved_chunks and getattr(gemini_service, "last_wait_seconds", None):
                        wait_text = gemini_service._format_wait_time(gemini_service.last_wait_seconds)
                        st.markdown(
                            f"<div style='font-size:0.78rem; color:#8a6d3b; background:#fff8d6; border-radius:999px; padding:2px 8px; display:inline-block; margin-bottom:0.35rem;'>⏳ Reset in {wait_text}</div>",
                            unsafe_allow_html=True,
                        )

                    # C. Display citations
                    if citations:
                        with st.expander("📚 View Source Citations"):
                            for idx, source in enumerate(citations):
                                st.caption(f"**Source {idx + 1}: {source['filename']} (Chunk {source['chunk_index']})**")
                                st.text(source['text'])

                    # D. Generate and display follow-up suggestions
                    context_preview = "\n\n---\n\n".join(retrieved_chunks[:2]) if retrieved_chunks else ""
                    followup_questions = gemini_service.generate_followup_questions(
                        user_query, 
                        ai_response, 
                        context_preview
                    )
                    
                    if followup_questions:
                        render_followup_suggestions(followup_questions)

                    # E. Save to database
                    try:
                        sql_client.save_message(st.session_state.session_id, "assistant", ai_response, citations)
                    except Exception as e:
                        logger.error(f"Failed to save message: {str(e)}")
                        st.warning("Could not save the conversation history locally.")

                except Exception as e:
                    logger.error(f"Chat pipeline failed: {str(e)}")
                    st.error("Something went wrong while processing your request. Please try again.")

if __name__ == "__main__":
    main()
