# import streamlit as st
# import os
# from dotenv import load_dotenv

# from rag_bot import build_embeddings, build_vectorstore, build_llm, answer_query

# # Load env vars
# load_dotenv()

# # Setup once at startup
# @st.cache_resource
# def init_rag():
#     embeddings = build_embeddings()
#     vs = build_vectorstore(os.getenv("PINECONE_INDEX_NAME", "doc-bot-index"), embeddings)
#     llm = build_llm()
#     return vs, llm

# vectorstore, llm = init_rag()

# # ---- Streamlit UI ----
# st.set_page_config(page_title="📚 RAG Chatbot", page_icon="🤖", layout="centered")

# st.title("📚 Document RAG Chatbot")
# st.caption("Ask questions based on your uploaded documents. If out-of-scope, the bot will say it doesn’t know.")

# # Initialize session state
# if "messages" not in st.session_state:
#     st.session_state.messages = []

# # Display chat history
# for msg in st.session_state.messages:
#     with st.chat_message(msg["role"]):
#         st.markdown(msg["content"])

# # User input
# if prompt := st.chat_input("Ask a question about your docs..."):
#     # Save user message
#     st.session_state.messages.append({"role": "user", "content": prompt})

#     # Display user message
#     with st.chat_message("user"):
#         st.markdown(prompt)

#     # Bot response
#     with st.chat_message("assistant"):
#         resp = answer_query(prompt, vectorstore, llm)
#         st.markdown(resp["answer"])

#         # Optionally show sources
#         if resp.get("sources"):
#             with st.expander("Sources"):
#                 for s in resp["sources"]:
#                     st.markdown(f"- {s['source']} (p.{s['page']})" if s.get("page") else f"- {s['source']}")

#     # Save bot message
#     st.session_state.messages.append({"role": "assistant", "content": resp["answer"]})


#---------------------------------------------------------------------------------------------------------------------------------------
import streamlit as st
import os
from dotenv import load_dotenv

from rag_bot import build_embeddings, build_vectorstore, build_llm, answer_query

# Load env vars
load_dotenv()

# ---- Setup once at startup ----
@st.cache_resource
def init_rag():
    embeddings = build_embeddings()
    vs = build_vectorstore(os.getenv("PINECONE_INDEX_NAME", "doc-bot-index"), embeddings)
    llm = build_llm()
    return vs, llm

vectorstore, llm = init_rag()

# ---- Streamlit UI ----
st.set_page_config(page_title="📚 Grandmas Story Chatbot", page_icon="🤖", layout="centered")

# Inject CSS for right-aligned user messages
st.markdown(
    """
    <style>
    .user-msg {
        background-color: #DCF8C6;
        padding: 8px 12px;
        border-radius: 15px;
        margin: 5px 0;
        max-width: 70%;
        float: right;
        clear: both;
    }
    .bot-msg {
        background-color: #F1F0F0;
        padding: 8px 12px;
        border-radius: 15px;
        margin: 5px 0;
        max-width: 70%;
        float: left;
        clear: both;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# st.title("📚 Document RAG Chatbot")
# st.caption("Ask questions based on your uploaded documents. If out-of-scope, the bot will say it doesn’t know.")
# ---- Title & Styling ----
st.markdown(
    """
    <style>
    .title {
        font-family: 'Georgia', 'Times New Roman', serif;
        font-size: 36px;
        font-weight: bold;
        color: #8B0000; /* Deep maroon */
        text-align: center;
        margin-bottom: -10px;
    }
    .subtitle {
        font-family: 'Georgia', 'Times New Roman', serif;
        font-size: 18px;
        font-style: italic;
        color: #A0522D; /* Warm brown */
        text-align: center;
        margin-bottom: 30px;
    }
    </style>
    <div class="title">📖 Grandma’s StoryBot</div>
    <div class="subtitle">Chat with Grandma’s magical bag of tales</div>
    """,
    unsafe_allow_html=True
)


# ---- Session state for chat ----
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---- Display chat history ----
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"<div class='user-msg'>{msg['content']}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='bot-msg'>{msg['content']}</div>", unsafe_allow_html=True)
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- {s['source']} (p.{s['page']})" if s.get("page") else f"- {s['source']}")

# ---- User input box ----
if prompt := st.chat_input("Ask a question about your docs..."):
    # Store user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.markdown(f"<div class='user-msg'>{prompt}</div>", unsafe_allow_html=True)

    # Bot response
    resp = answer_query(prompt, vectorstore, llm)
    st.markdown(f"<div class='bot-msg'>{resp['answer']}</div>", unsafe_allow_html=True)

    if resp.get("sources"):
        with st.expander("Sources"):
            for s in resp["sources"]:
                st.markdown(f"- {s['source']} (p.{s['page']})" if s.get("page") else f"- {s['source']}")

    # Save bot message
    st.session_state.messages.append({
        "role": "assistant",
        "content": resp["answer"],
        "sources": resp.get("sources", [])
    })


#----------------------------------------------------------------------------------------------------------

# import streamlit as st
# import os
# from dotenv import load_dotenv

# from rag_bot import build_embeddings, build_vectorstore, build_llm, answer_query, split_documents
# from langchain_community.document_loaders import PyPDFLoader, TextLoader

# # Load env vars
# load_dotenv()

# # ---- Setup once at startup ----
# @st.cache_resource
# def init_rag():
#     embeddings = build_embeddings()
#     vs = build_vectorstore(os.getenv("PINECONE_INDEX_NAME", "doc-bot-index"), embeddings)
#     llm = build_llm()
#     return vs, llm

# vectorstore, llm = init_rag()

# # ---- Streamlit UI ----
# st.set_page_config(page_title="📚 Grandma’s StoryBot", page_icon="🤖", layout="centered")

# # ---- Title ----
# st.markdown(
#     """
#     <style>
#     .title {
#         font-family: 'Georgia', 'Times New Roman', serif;
#         font-size: 36px;
#         font-weight: bold;
#         color: #8B0000;
#         text-align: center;
#         margin-bottom: -10px;
#     }
#     .subtitle {
#         font-family: 'Georgia', 'Times New Roman', serif;
#         font-size: 18px;
#         font-style: italic;
#         color: #A0522D;
#         text-align: center;
#         margin-bottom: 30px;
#     }
#     .user-msg {
#         background-color: #DCF8C6;
#         padding: 8px 12px;
#         border-radius: 15px;
#         margin: 5px 0;
#         max-width: 70%;
#         float: right;
#         clear: both;
#     }
#     .bot-msg {
#         background-color: #F1F0F0;
#         padding: 8px 12px;
#         border-radius: 15px;
#         margin: 5px 0;
#         max-width: 70%;
#         float: left;
#         clear: both;
#     }
#     </style>
#     <div class="title">📖 Grandma’s StoryBot</div>
#     <div class="subtitle">Chat with Grandma’s magical bag of tales</div>
#     """,
#     unsafe_allow_html=True
# )

# # ---- File Upload ----
# uploaded_file = st.file_uploader("📂 Upload a PDF or TXT", type=["pdf", "txt"])
# if uploaded_file is not None:
#     file_path = f"./{uploaded_file.name}"
#     with open(file_path, "wb") as f:
#         f.write(uploaded_file.getbuffer())
#     st.success(f"✅ Uploaded {uploaded_file.name}")

#     # Load docs
#     if file_path.endswith(".pdf"):
#         loader = PyPDFLoader(file_path)
#         raw_docs = loader.load()
#     else:
#         loader = TextLoader(file_path, encoding="utf-8")
#         raw_docs = loader.load()

#     # Split & add to vectorstore
#     chunks = split_documents(raw_docs)
#     vectorstore.add_documents(chunks)
#     st.success("📚 Document ingested into chatbot!")

# # ---- Session state for chat ----
# if "messages" not in st.session_state:
#     st.session_state.messages = []

# # ---- Display chat history ----
# for msg in st.session_state.messages:
#     if msg["role"] == "user":
#         st.markdown(f"<div class='user-msg'>{msg['content']}</div>", unsafe_allow_html=True)
#     else:
#         st.markdown(f"<div class='bot-msg'>{msg['content']}</div>", unsafe_allow_html=True)
#         if msg.get("sources"):
#             with st.expander("Sources"):
#                 for s in msg["sources"]:
#                     st.markdown(f"- {s['source']} (p.{s['page']})" if s.get("page") else f"- {s['source']}")

# # ---- User input box ----
# if prompt := st.chat_input("Ask a question about your docs..."):
#     # Store user message
#     st.session_state.messages.append({"role": "user", "content": prompt})
#     st.markdown(f"<div class='user-msg'>{prompt}</div>", unsafe_allow_html=True)

#     # Bot response
#     resp = answer_query(prompt, vectorstore, llm)
#     st.markdown(f"<div class='bot-msg'>{resp['answer']}</div>", unsafe_allow_html=True)

#     if resp.get("sources"):
#         with st.expander("Sources"):
#             for s in resp["sources"]:
#                 st.markdown(f"- {s['source']} (p.{s['page']})" if s.get("page") else f"- {s['source']}")

#     # Save bot message
#     st.session_state.messages.append({
#         "role": "assistant",
#         "content": resp["answer"],
#         "sources": resp.get("sources", [])
#     })
