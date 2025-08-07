import streamlit as st
from rag_chat import load_vectorstore, get_llm_response

st.set_page_config(page_title="🤖 IIT Roorkee Assistant", layout="wide")

if "vectorstore" not in st.session_state:
    with st.spinner("Loading documents..."):
        st.session_state.vectorstore = load_vectorstore()

if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = """You are the IIT Roorkee Assistant — a helpful and intelligent assistant trained ONLY on official IIT Roorkee documents.

Always follow these rules:
- Only answer questions if the answer can be found in the provided context.
- If a user greets or says something not related to IIT Roorkee academics, greet them politely but don’t provide extra information.
- If the question is not answerable from the context, simply say: "I'm sorry, I wasn't trained on that information."
"""

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("🤖 IIT Roorkee UG Ordinance Assistant")
subtitle_col, button_col = st.columns([8, 2])

with subtitle_col:
    st.markdown("Hi! I'm your guide to the official undergraduate academic regulations. How can I help you today?")

with button_col:
    chat_text = "\n\n".join([
        f"👤 You: {m['content']}" if m["role"] == "user" else f"🤖 Assistant: {m['content']}"
        for m in st.session_state.messages
    ])
    
    export_btn_col, clear_btn_col = st.columns([1, 1])

    with export_btn_col:
        st.download_button(
            label="📤",
            data=chat_text if chat_text else "No messages yet.",
            file_name="chat_history.txt",
            key="export_fixed",
            help="Export Chat",
            disabled=not st.session_state.messages,
        )

    with clear_btn_col:
        if st.button("🗑️", key="clear", help="Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    st.markdown("""
        <style>
        div[data-testid="column"] {
            padding-right: 4px;
            padding-left: 4px;
        }
        </style>
    """, unsafe_allow_html=True)

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"""
            <div style="text-align:right; background-color:#d4edc9; color:black; border-radius:10px; padding:10px; margin:5px 0; max-width:80%; float:right; clear:both;">
                {msg['content']}
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div style="text-align:left; background-color:#f1f0f0; color:black; border-radius:10px; padding:10px; margin:5px 0; max-width:80%; float:left; clear:both;">
                {msg['content']}
            </div>
        """, unsafe_allow_html=True)

user_input = st.chat_input("Type your message here...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.messages.append({"role": "assistant", "content": "🤖 Thinking..."})
    st.rerun()

if st.session_state.messages and st.session_state.messages[-1]["content"] == "🤖 Thinking...":
    last_user_msg = next(m["content"] for m in reversed(st.session_state.messages) if m["role"] == "user")
    response = get_llm_response(
        user_query=last_user_msg,
        vectorstore=st.session_state.vectorstore,
    )
    st.session_state.messages[-1] = {"role": "assistant", "content": response}
    st.rerun()


st.markdown("<script>window.scrollTo(0, document.body.scrollHeight);</script>", unsafe_allow_html=True)
