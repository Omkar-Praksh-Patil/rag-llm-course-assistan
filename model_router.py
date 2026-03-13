import os
import time
import requests
import google.generativeai as genai
from google.api_core import exceptions
from dotenv import load_dotenv

load_dotenv()

class SmartModelSelector:
    """
    Handles robust LLM routing and fallback logic.
    Prioritizes Gemini API (if available) and falls back to local Ollama models.
    """
    def __init__(self):
        self.gemini_available = True
        self.last_gemini_failure = 0
        self.gemini_cooldown = 60
        
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)
        else:
            self.gemini_available = False
    
    def setup_gemini(self):
        """
        Initializes and returns the Gemini GenerativeModel instance if available.
        Raises an exception if API key is missing or model is in cooldown.
        """
        if not self.gemini_available:
            raise Exception("Gemini API key not configured")
        
        if time.time() - self.last_gemini_failure < self.gemini_cooldown:
            raise Exception("Gemini in cooldown period")
        
        return genai.GenerativeModel('gemini-2.0-flash-exp')
    
    def gemini_inference(self, prompt):
        """
        Executes a prompt against the Gemini API.
        Automatically handles errors and triggers a cooldown period on failure.
        """
        try:
            model = self.setup_gemini()
            response = model.generate_content(
                prompt,
                generation_config={
                    'temperature': 0.3,
                    'top_p': 0.8,
                    'max_output_tokens': 2000,
                }
            )
            return {"response": response.text}
        except Exception as e:
            self.gemini_available = False
            self.last_gemini_failure = time.time()
            return {"response": f"❌ Gemini Error: {str(e)}"}
    
    def ollama_inference(self, prompt, model_name="llama3.2:latest"):
        """
        Executes a prompt against a local Ollama model.
        Includes timeout handling and connection error catching.
        """
        try:
            timeout = 120
            
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": model_name,
                    "prompt": prompt,
                    "stream": False
                },
                timeout=timeout
            )
            response.raise_for_status()
            return {"response": response.json()["response"]}
        except requests.exceptions.Timeout:
            return {"response": f"⏰ {model_name} timeout. Question too complex. Try Mistral or Gemini instead."}
        except requests.exceptions.ConnectionError:
            return {"response": "❌ Ollama not running. Start with 'ollama serve'"}
        except Exception as e:
            return {"response": f"❌ {model_name} error: {str(e)}"}
    
    def inference(self, prompt, model_name=None):
        """
        Main routing function. 
        If model_name is None, it attempts Gemini first, then falls back to local models.
        Otherwise, routes to the explicitly requested model.
        """
        if model_name is None:
            if self.gemini_available and time.time() - self.last_gemini_failure > self.gemini_cooldown:
                result = self.gemini_inference(prompt)
                if "❌" not in result["response"]:
                    return result, "Gemini 2.0 Flash"
            
            result = self.ollama_inference(prompt, "llama3.2:latest")
            return result, "Llama 3.2"
        
        elif model_name == "gemini":
            result = self.gemini_inference(prompt)
            return result, "Gemini 2.0 Flash"
        
        else:
            model_display_name = {
                "llama3.2:latest": "Llama 3.2",
                "llama3:latest": "Llama 3",
            }.get(model_name, model_name)
            
            result = self.ollama_inference(prompt, model_name)
            return result, model_display_name

model_selector = SmartModelSelector()
