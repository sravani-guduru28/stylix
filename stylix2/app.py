import streamlit as st
import os
import json
import hashlib
from groq import Groq
from dotenv import load_dotenv
from datetime import datetime

# Load environment variables
load_dotenv()

# --- Configuration & Setup ---
st.set_page_config(
    page_title="GenAI Content Maven",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Aesthetic Custom CSS ---
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #0E1117;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #161B22;
        border-right: 1px solid #30363D;
    }

    /* Headings */
    h1, h2, h3, h4, h5, h6 {
        color: #E6EDF3 !important;
        font-weight: 600;
    }
    
    /* Inputs */
    .stTextInput input, .stSelectbox div, .stTextArea textarea {
        background-color: #0D1117;
        color: #C9D1D9;
        border: 1px solid #30363D;
        border-radius: 8px;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #7D5BA6 0%, #5B4896 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(125, 91, 166, 0.3);
    }
    
    /* Cards/Containers */
    .css-1r6slb0, .css-12oz5g7 { 
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }

    /* Custom Classes */
    .glass-card {
        background: rgba(22, 27, 34, 0.7);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(48, 54, 61, 0.5);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
    }
    
    .feature-text {
        color: #8B949E;
        font-size: 0.9rem;
    }
    
    .highlight {
        color: #D2A8FF;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# --- Helper Functions for Data Persistence ---

USERS_FILE = 'users.json'
HISTORY_FILE = 'content_history.json'

def init_db():
    if not os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'w') as f:
            json.dump({}, f)
    if not os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'w') as f:
            json.dump([], f)

def load_data(filename):
    try:
        with open(filename, 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {} if filename == USERS_FILE else []

def save_data(filename, data):
    with open(filename, 'w') as f:
        json.dump(data, f, indent=4)

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def check_password(stored_hash, password):
    return stored_hash == hashlib.sha256(password.encode()).hexdigest()

# --- AI Generation ---

def generate_content(client, topic, platform, tone, language):
    """Generates content using Groq's Llama 3.3 70B."""
    prompt = f"""
    Act as a professional social media manager.
    Create a {platform} post about "{topic}".
    
    Constraints:
    - Language: {language}
    - Tone: {tone}
    - Platform Requirements:
      - Instagram: engaging caption, 15-20 relevant hashtags, emoji usage.
      - Twitter: concise, under 280 chars if possible (or thread), relevant hashtags.
      - LinkedIn: professional, thought leadership style, structred.
      - WhatsApp: conversational, direct, easy to read.
    
    Output only the content of the post, no preamble.
    """
    
    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a creative social media content generator expert."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=1024,
            top_p=1,
            stream=False,
            stop=None,
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"

# --- Main Application Logic ---

def main():
    init_db()
    
    # Initialize Session State
    if 'user' not in st.session_state:
        st.session_state.user = None
    if 'page' not in st.session_state:
        st.session_state.page = "Home"

    # Sidebar Navigation
    with st.sidebar:
        st.title("✨ GenAI Maven")
        
        if st.session_state.user:
            st.success(f"Welcome, {st.session_state.user}")
            st.markdown("---")
            if st.button("Generate Content", use_container_width=True):
                st.session_state.page = "Generator"
            if st.button("History", use_container_width=True):
                st.session_state.page = "History"
            st.markdown("---")
            if st.button("Logout", use_container_width=True):
                st.session_state.user = None
                st.session_state.page = "Home"
                st.rerun()
        else:
            if st.button("Home", use_container_width=True):
                st.session_state.page = "Home"
            if st.button("Login / Signup", use_container_width=True):
                st.session_state.page = "Login"

        st.markdown("---")
        st.caption("Powered by Llama 3.3 70B & Groq")

    # Page Routing
    if st.session_state.page == "Home":
        show_home()
    elif st.session_state.page == "Login":
        show_login()
    elif st.session_state.page == "Generator":
        if st.session_state.user:
            show_generator()
        else:
            st.session_state.page = "Login"
            st.rerun()
    elif st.session_state.page == "History":
        if st.session_state.user:
            show_history()
        else:
            st.session_state.page = "Login"
            st.rerun()

# --- Page Functions ---

def show_home():
    st.title("Welcome to GenAI Content Maven")
    st.markdown("### 🚀 Elevate Your Social Media Presence")
    
    st.markdown("""
    <div class="glass-card">
        <h4>About the Project</h4>
        <p class="feature-text">
        This tool harnesses the power of <span class="highlight">Llama 3.3 70B</span> to generate tailored content for your social media platforms. 
        Whether you need a witty Tweet, an aesthetic Instagram caption, or a professional LinkedIn article, we've got you covered.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("#### 📸 Instagram")
        st.caption("Captions & Hashtags")
    with col2:
        st.markdown("#### 🐦 Twitter")
        st.caption("Threads & Tweets")
    with col3:
        st.markdown("#### 💼 LinkedIn")
        st.caption("Professional Posts")
    with col4:
        st.markdown("#### 💬 WhatsApp")
        st.caption("Broadcast Messages")

    st.markdown("---")
    st.info("Please login to start generating content!")

def show_login():
    st.title("Authentication")
    
    tab1, tab2 = st.tabs(["Login", "Sign Up"])
    
    users = load_data(USERS_FILE)

    with tab1:
        st.subheader("Login")
        login_user = st.text_input("Username", key="login_user")
        login_pass = st.text_input("Password", type="password", key="login_pass")
        
        if st.button("Log In"):
            if login_user in users and check_password(users[login_user], login_pass):
                st.session_state.user = login_user
                st.session_state.page = "Generator"
                st.rerun()
            else:
                st.error("Invalid username or password")

    with tab2:
        st.subheader("Sign Up")
        new_user = st.text_input("Choose Username", key="new_user")
        new_pass = st.text_input("Choose Password", type="password", key="new_pass")
        
        if st.button("Create Account"):
            if new_user in users:
                st.error("Username already exists")
            elif new_user and new_pass:
                users[new_user] = hash_password(new_pass)
                save_data(USERS_FILE, users)
                st.success("Account created! You can now log in.")
            else:
                st.warning("Please fill in all fields")

def show_generator():
    st.title("✨ Content Generator")
    
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or "your_groq_api_key" in api_key:
        st.error("⚠️ GROQ_API_KEY not found or invalid in .env file.")
        st.stop()
        
    client = Groq(api_key=api_key)

    with st.container():
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            topic = st.text_input("What is your post about?", placeholder="e.g., The future of AI in content creation")
            platform = st.selectbox("Platform", ["Instagram", "Twitter", "LinkedIn", "WhatsApp"])
        with col2:
            language = st.selectbox("Language", ["English", "Spanish", "French", "German", "Hindi", "Telugu"])
            tone = st.select_slider("Tone", options=["Funny", "Casual", "Professional", "Inspirational", "Sales-y"], value="Casual")
        st.markdown('</div>', unsafe_allow_html=True)

    if st.button("Generate Magic 🪄", use_container_width=True):
        if not topic:
            st.warning("Please enter a topic first.")
        else:
            with st.spinner("Weaving words..."):
                generated_text = generate_content(client, topic, platform, tone, language)
                
                st.markdown("### 📝 Result")
                st.text_area("Copy your content:", value=generated_text, height=300)
                
                # Save to History
                history = load_data(HISTORY_FILE)
                new_entry = {
                    "user": st.session_state.user,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "topic": topic,
                    "platform": platform,
                    "content": generated_text
                }
                history.append(new_entry)
                save_data(HISTORY_FILE, history)
                st.success("Saved to history!")

def show_history():
    st.title("📜 Generation History")
    
    history = load_data(HISTORY_FILE)
    user_history = [h for h in history if h['user'] == st.session_state.user]
    
    if not user_history:
        st.info("No history found. Go generate something!")
    else:
        for item in reversed(user_history):
            with st.expander(f"{item['platform']} - {item['topic']} ({item['timestamp']})"):
                st.code(item['content'], language="markdown")

if __name__ == "__main__":
    main()
