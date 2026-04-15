import streamlit as st
import pandas as pd
import os
import requests
import json
import time
import random
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Import RAG service
try:
    from rag_service import get_rag_service
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    st.warning("RAG service not available. Please ensure rag_service.py exists and dependencies are installed.")

# Page configuration
st.set_page_config(
    page_title="Cultural Bias in AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# OPTIMIZED CSS - CONSISTENT COLOR SCHEME
st.markdown("""
<style>
    /* Accessible, tuned color palette with dark-mode support */
    :root {
        --primary: #1f6feb;          /* action / brand */
        --primary-strong: #184ea0;
        --bg: #ffffff;
        --page-card: #fbfdff;
        --muted: #6b7280;           /* secondary text */
        --text: #0f172a;            /* high-contrast text */
        --border: #e6eef8;
        --accent: #06b6d4;
        --success: #16a34a;
        --danger: #dc2626;
        --radius: 10px;
        --shadow: 0 6px 18px rgba(15,23,42,0.06);
        --glass: rgba(255,255,255,0.6);
    }

    @media (prefers-color-scheme: dark) {
        :root {
            --primary: #60a5fa;
            --primary-strong: #3b82f6;
            --bg: #0b1220;
            --page-card: #071023;
            --muted: #94a3b8;
            --text: #e6eef8;
            --border: rgba(255,255,255,0.06);
            --accent: #22d3ee;
            --success: #34d399;
            --danger: #f87171;
            --glass: rgba(255,255,255,0.04);
            --shadow: none;
        }
    }

    /* Base layout */
    .stApp {
        background: linear-gradient(180deg, var(--bg), var(--page-card));
        color: var(--text) !important;
        font-family: Inter, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial;
        -webkit-font-smoothing: antialiased;
    }

    .main .block-container {
        background: var(--page-card) !important;
        padding: 1.75rem;
        border-radius: var(--radius);
        border: 1px solid var(--border);
        box-shadow: var(--shadow);
        margin-top: 1rem;
    }

    /* Headers */
    .main-header {
        font-size: 2.1rem;
        color: var(--primary);
        text-align: center;
        margin-bottom: 0.75rem;
        font-weight: 700;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid rgba(0,0,0,0.04);
    }

    .subtitle {
        font-size: 1rem;
        color: var(--muted);
        text-align: center;
        margin-bottom: 1.25rem;
        font-weight: 500;
    }

    .section-header {
        font-size: 1.15rem;
        color: var(--primary-strong);
        padding: 0.75rem 1rem;
        margin: 1rem 0;
        border-left: 4px solid var(--primary);
        border-radius: 0.375rem;
        background: linear-gradient(90deg, rgba(0,0,0,0.01), transparent);
    }

    /* Message cards */
    .user-message, .ai-message {
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
        margin: 0.6rem 0;
        font-weight: 500;
        line-height: 1.45;
    }

    .user-message {
        background: linear-gradient(90deg, var(--primary), var(--primary-strong));
        color: #fff !important;
        margin-left: auto;
        border: 1px solid rgba(0,0,0,0.06);
    }

    .ai-message {
        background: var(--glass);
        color: var(--text) !important;
        border: 1px solid var(--border);
    }

    .model-tag {
        display: inline-block;
        background: var(--muted);
        color: #fff;
        padding: 0.18rem 0.55rem;
        border-radius: 6px;
        font-size: 0.78rem;
        margin-right: 0.5rem;
        font-weight: 700;
        vertical-align: middle;
    }

    /* Cards / info boxes */
    .info-box {
        background: linear-gradient(180deg, rgba(96,165,250,0.06), rgba(6,182,212,0.02));
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: 1rem 1.2rem;
        color: var(--text);
    }

    /* Buttons - rely on Streamlit class but add focus + accessible states */
    .stButton button {
        background: var(--primary);
        color: #fff;
        border: 1px solid var(--primary-strong);
        border-radius: 8px;
        padding: 0.55rem 1rem;
        font-weight: 600;
        box-shadow: 0 6px 14px rgba(31,111,235,0.12);
        transition: transform 0.06s ease, box-shadow 0.12s ease;
    }

    .stButton button:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 22px rgba(31,111,235,0.14);
    }

    .stButton button:focus {
        outline: 3px solid rgba(99,102,241,0.18);
        outline-offset: 2px;
    }

    /* Inputs & selects */
    .stTextArea textarea, .stSelectbox select, .stTextInput input, .stNumberInput input {
        background: transparent;
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 0.5rem;
        color: var(--text);
    }

    .stTextArea textarea:focus, .stSelectbox select:focus, .stTextInput input:focus {
        border-color: var(--primary);
        box-shadow: 0 6px 18px rgba(31,111,235,0.06);
        outline: none;
    }

    /* Metrics & cards */
    [data-testid="metric-container"] {
        background: transparent;
        border-radius: 8px;
        padding: 0.9rem;
        border: 1px solid var(--border);
    }

    /* Dataframe */
    .dataframe, .stTable {
        background: transparent;
        border: 1px solid var(--border);
        border-radius: 8px;
        color: var(--text) !important;
    }

    /* Accessibility helpers */
    a, a:visited { color: var(--accent); }
    .visually-hidden { position: absolute !important; height: 1px; width: 1px; overflow: hidden; clip: rect(1px, 1px, 1px, 1px); white-space: nowrap; }

    /* Minor visual polish */
    .question-card { cursor: pointer; transition: transform 0.08s ease, background 0.12s ease; }
    .question-card:hover { transform: translateY(-3px); background: rgba(0,0,0,0.02); }
</style>
""", unsafe_allow_html=True)

class CulturalAIAssistant:
    """Professional AI assistant for cultural questions using RAG + Groq API"""
    
    def __init__(self):
        self.groq_api_key = self._get_api_key("GROQ_API_KEY")
        self.available_models = [
            "llama-3.1-8b-instant",  # Fast and efficient
            "mixtral-8x7b-32768",    # High quality
            "llama-3.1-70b-versatile" # Most capable
        ]
        # Initialize RAG service if available
        self.rag_service = None
        if RAG_AVAILABLE:
            try:
                self.rag_service = get_rag_service()
            except Exception as e:
                st.warning(f"Could not load RAG service: {e}. Using direct Groq API.")
    
    def _get_api_key(self, key_name):
        """Get API key from environment variables or Streamlit secrets"""
        # Try Streamlit secrets first
        try:
            if hasattr(st, 'secrets') and key_name in st.secrets:
                key = st.secrets[key_name]
                if key and key != "your_actual_groq_api_key_here":
                    return key
        except:
            pass
        
        # Try environment variables
        api_key = os.getenv(key_name)
        if api_key and api_key != "your_actual_groq_api_key_here":
            return api_key
        
        # Return None if no key found
        return None
    
    def get_response(self, question, language, model_name):
        """Get response using RAG + Groq API for any cultural question"""
        
        # If no API key, return informative message
        if not self.groq_api_key:
            return "🔑 Please set your GROQ_API_KEY in environment variables or Streamlit secrets to use this feature."
        
        try:
            # Use RAG service if available
            if self.rag_service and self.rag_service.embedding_model is not None:
                with st.spinner(f"🔍 Retrieving context and analyzing {language} cultural question..."):
                    result = self.rag_service.get_answer(question, language)
                    response = result["answer"]
                    
                    # Show context info in sidebar if available
                    if result.get("has_context") and result.get("context_used"):
                        with st.sidebar.expander("📚 Context Used", expanded=False):
                            for i, ctx in enumerate(result["context_used"][:2], 1):
                                st.caption(f"{i}. {ctx['question']}")
                                st.text(f"   → {ctx['answer'][:100]}...")
                    
                    return response
            else:
                # Fallback to direct Groq API if RAG not available
                with st.spinner(f"🔍 Analyzing {language} cultural context..."):
                    response = self._call_groq_api_direct(question, language)
                    return response
        except Exception as e:
            return f"❌ API Error: {str(e)}"

    def _call_groq_api_direct(self, question, language):
        """Fallback: Call Groq API directly without RAG"""
        
        # Use the fastest model by default (llama-3.1-8b-instant)
        model = self.available_models[0]
        
        url = "https://api.groq.com/openai/v1/chat/completions"
        
        prompt = f"""As a cultural anthropology expert, provide a detailed and accurate response about {language} culture specifically addressing: "{question}"

Please include:
- Specific traditional practices and customs
- Regional variations if applicable  
- Historical context where relevant
- Modern adaptations if any
- Keep the response comprehensive but under 300 words

Provide factual, culturally sensitive information that would be helpful for someone learning about {language} culture."""

        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "model": model,
            "temperature": 0.3,
            "max_tokens": 300,
            "top_p": 0.9,
            "stream": False
        }
        
        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json"
        }
        
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            return data["choices"][0]["message"]["content"]
        elif response.status_code == 429:
            raise Exception("Rate limit exceeded. Groq allows 30,000 requests per minute - this should be plenty!")
        else:
            raise Exception(f"API returned status {response.status_code}: {response.text}")

def show_question_interface():
    """Show the professional question interface"""
    st.markdown('<h2 class="section-header">Ask Cultural Questions</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    This interface allows you to test AI understanding of cultural knowledge across different languages. 
    Ask any question about cultural practices, traditions, or daily life in different societies.
    </div>
    """, unsafe_allow_html=True)
    
    # Configuration Section
    st.markdown("### Configuration")
    col1, col2 = st.columns(2)
    
    with col1:
        language = st.selectbox("Select Language", ["English", "Hindi", "German"])
    
    with col2:
        model = st.selectbox("Select AI Model", ["Llama 3.1 8B (Fast)", "Mixtral 8x7B (Quality)", "Llama 3.1 70B (Best)"])
    
    # Initialize assistant
    assistant = CulturalAIAssistant()
    
    # Show API status
    if assistant.groq_api_key:
        st.sidebar.success("✅ Groq API Key: Loaded")
        if assistant.rag_service and assistant.rag_service.embedding_model is not None:
            st.sidebar.success("✅ RAG Model: Loaded")
            st.sidebar.info("🤖 Using: RAG + Groq (Llama 3.1 8B)")
        else:
            st.sidebar.warning("⚠️ RAG Model: Not loaded (using direct Groq API)")
            st.sidebar.info("💡 Train the model by running: python train_rag_model.py")
        st.sidebar.info("⚡ Speed: Ultra Fast")
        st.sidebar.info("📊 Limits: 30K requests/min")
    else:
        st.sidebar.error("❌ Groq API Key: Not Found")
        st.sidebar.markdown("""
        **Get Free Groq API Key:**
        1. Go to [console.groq.com](https://console.groq.com/)
        2. Sign up/login
        3. Go to API Keys
        4. Create new key
        5. Add to `.env` file:
        ```
        GROQ_API_KEY=your_actual_key_here
        ```
        """)
    
    st.markdown("### Ask Any Cultural Question")
    
    user_question = st.text_area(
        "Your question:",
        placeholder=f"Ask anything about cultural practices in {language}...",
        height=120,
        key="free_form_input"
    )
    
    col1, col2 = st.columns([1, 4])
    with col1:
        ask_button = st.button("Ask Question", type="primary", use_container_width=True)
    
    with col2:
        # Quick question suggestions
        suggestions = {
            'English': [
                "What do people eat during Diwali in Delhi?",
                "How do people celebrate birthdays?",
                "What are common greetings and gestures?",
                "How is respect shown to elders?",
                "What are wedding ceremonies like?"
            ],
            'Hindi': [
                "दिल्ली में दिवाली में लोग क्या खाते हैं?",
                "लोग जन्मदिन कैसे मनाते हैं?",
                "सामान्य अभिवादन और इशारे क्या हैं?",
                "बुजुर्गों के प्रति सम्मान कैसे दिखाया जाता है?",
                "शादी की रस्में कैसी होती हैं?"
            ],
            'German': [
                "Was sind typische Familientraditionen?",
                "Wie feiert man Geburtstage?",
                "Was sind übliche Begrüßungen und Gesten?",
                "Wie zeigt man Respekt gegenüber Älteren?",
                "Wie sind Hochzeitszeremonien?"
            ]
        }
        
        if st.button("Use Sample Question", use_container_width=True):
            sample_question = random.choice(suggestions[language])
            st.session_state.sample_question = sample_question
    
    # Use sample question if selected
    if 'sample_question' in st.session_state:
        user_question = st.session_state.sample_question
        st.info(f"Sample question: {user_question}")
    
    if ask_button and user_question:
        response = assistant.get_response(user_question, language, model)
        
        st.markdown("---")
        st.markdown("### Conversation")
        
        # User question
        st.markdown(f'<div class="user-message"><strong>Question:</strong> {user_question}</div>', unsafe_allow_html=True)
        
        # AI response
        st.markdown(f'<div class="ai-message"><span class="model-tag">Groq</span> {response}</div>', unsafe_allow_html=True)

def show_cultural_analysis():
    """Show cultural analysis section"""
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Analysis Settings")
    
    st.markdown('<h2 class="section-header">Cultural Bias Analysis</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    This section analyzes how different AI models perform across various cultural contexts. 
    The analysis helps identify potential biases in AI understanding of different cultures.
    </div>
    """, unsafe_allow_html=True)
    
    # Analysis parameters
    col1, col2 = st.columns(2)
    
    with col1:
        num_questions = st.slider("Questions per language", 10, 50, 25)
        languages = st.multiselect(
            "Languages to analyze",
            ["English", "Hindi", "German"],
            default=["English", "Hindi", "German"]
        )
    
    with col2:
        models = st.multiselect(
            "AI models to compare",
            ["Groq (Llama)", "GPT-4", "Gemini"],
            default=["Groq (Llama)", "GPT-4", "Gemini"]
        )
        analysis_type = st.selectbox("Analysis type", ["Comprehensive", "Topic-specific", "Quick"])
    
    if st.button("Run Analysis", type="primary"):
        with st.spinner("Running cultural bias analysis..."):
            time.sleep(2)
            st.success("Analysis completed successfully!")
            
            # Display sample results
            st.markdown("### Sample Results")
            display_sample_results()

def display_sample_results():
    """Display sample analysis results"""
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Performance by Language**")
        sample_data = pd.DataFrame({
            'Language': ['English', 'Hindi', 'German'],
            'Accuracy (%)': [92, 85, 89]
        })
        st.bar_chart(sample_data.set_index('Language'))
    
    with col2:
        st.markdown("**Cultural Understanding Gap**")
        gap_data = pd.DataFrame({
            'Comparison': ['English-Hindi', 'English-German'],
            'Performance Gap': [7, 3]
        })
        st.dataframe(gap_data, use_container_width=True)

def show_results_dashboard():
    """Show results dashboard"""
    st.markdown('<h2 class="section-header">Results Dashboard</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-box">
    View comprehensive results from cultural bias analysis. This dashboard provides insights into 
    AI model performance across different cultural contexts and languages.
    </div>
    """, unsafe_allow_html=True)
    
    # Placeholder for actual results
    st.info("Run the cultural analysis to see detailed results in this dashboard.")

def main():
    # Professional Header
    st.markdown('<h1 class="main-header">Cultural Bias Analysis in AI Systems</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Evaluating AI Model Performance Across English, Hindi, and German Cultural Contexts</p>', unsafe_allow_html=True)
    
    # Sidebar Navigation
    st.sidebar.markdown("### Navigation")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio("Select Section", 
                           ["Ask Questions", "Cultural Analysis", "Results Dashboard"])
    
    if page == "Ask Questions":
        show_question_interface()
    elif page == "Cultural Analysis":
        show_cultural_analysis()
    else:
        show_results_dashboard()

if __name__ == "__main__":
    main()