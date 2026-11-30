import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
from style_utils import add_custom_css
from gemini_client import get_mindwell_response_stream
from supabase_client import get_supabase_client, create_chat_conversation, save_chat_message

st.set_page_config(page_title="MindWell Chatbot", page_icon="🧠")
add_custom_css()
st.title("MindWell: Your Mental Health Support Chatbot")

if 'user' not in st.session_state or st.session_state.user is None:
    st.warning("Please log in to access the MindWell Chatbot.")
    st.stop()
    
supabase = get_supabase_client()

st.info("This is a safe space to express your thoughts and feelings. All conversations are automatically saved privately to your account for you to review later.", icon="❤️")

if "mindwell_messages" not in st.session_state:
    st.session_state.mindwell_messages = [
        {"role": "assistant", "content": "Hello! I'm MindWell, your AI support companion. How are you feeling today?"}
    ]
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None

for message in st.session_state.mindwell_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("How are you feeling today?"):
    if st.session_state.conversation_id is None:
        st.session_state.conversation_id = create_chat_conversation(supabase)

    st.session_state.mindwell_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    if st.session_state.conversation_id:
        save_chat_message(supabase, st.session_state.conversation_id, "user", prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        stream = get_mindwell_response_stream(st.session_state.mindwell_messages)
        
        for chunk in stream:
            if hasattr(chunk, 'text') and chunk.text:
                full_response += chunk.text
                message_placeholder.markdown(full_response + "▌")
        
        message_placeholder.markdown(full_response)
    
    st.session_state.mindwell_messages.append({"role": "assistant", "content": full_response})

    if st.session_state.conversation_id:
        save_chat_message(supabase, st.session_state.conversation_id, "assistant", full_response)
