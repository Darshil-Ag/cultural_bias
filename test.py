# test_final.py
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

def test_working_models():
    print("🧪 Testing Available Models...")
    
    models_to_test = [
        "gemini-2.0-flash",
        "gemini-2.5-flash", 
        "gemini-2.5-pro"
    ]
    
    for model in models_to_test:
        print(f"\n🔧 Testing: {model}")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={API_KEY}"
        
        payload = {
            "contents": [{
                "parts": [{"text": "What do people eat during Diwali in Delhi? Answer in 2 sentences."}]
            }]
        }
        
        try:
            response = requests.post(url, json=payload, timeout=10)
            print(f"📊 Status: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                answer = data['candidates'][0]['content']['parts'][0]['text']
                print(f"✅ SUCCESS: {answer[:100]}...")
            else:
                print(f"❌ Failed: {response.text[:200]}")
                
        except Exception as e:
            print(f"💥 Error: {str(e)}")

if __name__ == "__main__":
    test_working_models()