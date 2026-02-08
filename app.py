import streamlit as st
import pandas as pd
import pickle
import google.generativeai as genai
import os
from dotenv import load_dotenv

# --- CONFIGURATION ---
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("❌ Error: API Key not found. Please create a .env file.")
    st.stop()

genai.configure(api_key=GOOGLE_API_KEY)

# --- 1. LOAD MODEL ---
@st.cache_resource
def load_model():
    try:
        with open('farmer_model.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None

artifacts = load_model()

# --- 2. SESSION STATE SETUP ---
# This keeps the chat history alive
if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_crop" not in st.session_state:
    st.session_state.current_crop = None

# --- 3. AI CHAT FUNCTION (Debug Version) ---
def get_ai_response(user_query, context_crop, soil_data):
    """Generates a conversational response using Gemini"""
    
    system_prompt = f"""
    You are 'Dr. Kisan', an expert AI Agronomist for Indian farmers.
    
    CURRENT CONTEXT:
    - The user's farm is best suited for: {context_crop.upper()}
    - Soil Nitrogen: {soil_data['N']}
    - Soil Phosphorus: {soil_data['P']}
    - Soil Potassium: {soil_data['K']}
    - Rainfall: {soil_data['rain']} mm
    
    USER QUESTION: "{user_query}"
    
    INSTRUCTIONS:
    - Answer short and clearly.
    - Use simple English.
    - Focus only on {context_crop} farming.
    """
    try:
        model = genai.GenerativeModel('gemini-2.5-flash')
        response = model.generate_content(system_prompt)
        return response.text
    except Exception as e:
        # 🔴 THIS IS THE CHANGE: It will show the real error on the screen
        return f"⚠️ **Debug Error:** {str(e)}"

# --- 4. UI LAYOUT ---
st.set_page_config(page_title="Kisan-Mitra Chat", page_icon="🌾", layout="wide")

st.title("🌾 Kisan-Mitra: AI Crop Consultant")
st.markdown("### 🤖 Chat with Dr. Kisan about your Farm")

col1, col2 = st.columns([1, 2])

# === LEFT COLUMN: INPUTS ===
with col1:
    st.header("🌱 Soil Health Card")
    st.info("Enter soil test results to start:")
    
    n = st.slider("Nitrogen (N)", 0, 140, 50)
    p = st.slider("Phosphorus (P)", 5, 145, 50)
    k = st.slider("Potassium (K)", 5, 205, 50)
    temp = st.number_input("Temperature (°C)", value=25.0)
    hum = st.number_input("Humidity (%)", value=70.0)
    ph = st.slider("Soil pH", 0.0, 14.0, 6.5)
    rain = st.number_input("Rainfall (mm)", value=100.0)
    
    # When clicked, we reset the chat and start a new conversation
    if st.button("🚀 Analyze & Start Chat", type="primary"):
        if artifacts:
            # 1. ML Prediction
            model = artifacts['model']
            le = artifacts['le']
            input_data = [[n, p, k, temp, hum, ph, rain]]
            pred_idx = model.predict(input_data)[0]
            crop_name = le.inverse_transform([pred_idx])[0]
            
            # 2. Save Context
            st.session_state.current_crop = crop_name
            st.session_state.soil_context = {'N':n, 'P':p, 'K':k, 'rain':rain}
            
            # 3. Start Chat with Initial Guide
            initial_msg = f"**Hello Farmer!** 👋\n\nBased on your soil test, the best crop for you is **{crop_name.upper()}**.\n\nWould you like a guide on how to grow it, or do you have specific questions about fertilizers or diseases?"
            
            # Reset history
            st.session_state.messages = [{"role": "assistant", "content": initial_msg}]
            st.rerun() # Force refresh to show new chat

# === RIGHT COLUMN: CHAT INTERFACE ===
with col2:
    st.header("💬 Dr. Kisan (AI Agent)")
    
    # Display logic
    if st.session_state.current_crop is None:
        st.warning("👈 Please enter soil details and click 'Analyze' to start.")
    else:
        # 1. Show Chat History
        container = st.container(height=500)
        with container:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        # 2. Chat Input
        if prompt := st.chat_input(f"Ask about growing {st.session_state.current_crop}..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with container:
                with st.chat_message("user"):
                    st.markdown(prompt)

            # Get AI Response
            response_text = get_ai_response(prompt, st.session_state.current_crop, st.session_state.soil_context)
            
            # Add AI message
            st.session_state.messages.append({"role": "assistant", "content": response_text})
            with container:
                with st.chat_message("assistant"):
                    st.markdown(response_text)
