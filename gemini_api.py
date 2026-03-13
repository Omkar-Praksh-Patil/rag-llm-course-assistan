import google.generativeai as genai
import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Configure Gemini from .env file
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

def setup_gemini():
    """Setup Gemini client"""
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel('gemini-2.5-flash')      # ← same as test script # Latest fast model
        return model
    except Exception as e:
        st.error(f"❌ Gemini setup failed: {e}")
        return None

def gemini_inference(prompt):
    """Get response from Gemini 2.5 Flash"""
    try:
        model = setup_gemini()
        if not model:
            return {"response": "Gemini setup failed."}
        
        # Generate content
        response = model.generate_content(
            prompt,
            generation_config={
                'temperature': 0.3,
                'top_p': 0.8,
                'top_k': 40,
                'max_output_tokens': 1000,
            }
        )
        
        return {"response": response.text}
        
    except Exception as e:
        return {"response": f"❌ Gemini Error: {str(e)}"}