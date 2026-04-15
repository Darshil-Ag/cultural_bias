# test_groq.py
import os
import requests
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

def test_groq_api():
    if not GROQ_API_KEY:
        print("❌ GROQ_API_KEY not found")
        return
    
    url = "https://api.groq.com/openai/v1/chat/completions"
    
    payload = {
        "messages": [
            {
                "role": "user", 
                "content": "What do people eat during Diwali in Delhi? Answer in 2 sentences."
            }
        ],
        "model": "llama-3.1-8b-instant",
        "temperature": 0.3,
        "max_tokens": 150
    }
    
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    response = requests.post(url, headers=headers, json=payload)
    
    if response.status_code == 200:
        data = response.json()
        answer = data["choices"][0]["message"]["content"]
        print("✅ Groq API Working!")
        print(f"🤖 Response: {answer}")
    else:
        print(f"❌ Error: {response.status_code}")
        print(response.text)

if __name__ == "__main__":
    test_groq_api()