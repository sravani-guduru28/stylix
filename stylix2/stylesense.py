import streamlit as st
import os
import json
import hashlib
import cv2
import numpy as np
from PIL import Image
from groq import Groq
from dotenv import load_dotenv
from datetime import datetime

# Load environment variables
load_dotenv()

# --- Configuration & Setup ---
st.set_page_config(
    page_title="StyleSense | Vibrant AI Fashion",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- VIBRANT & INTERACTIVE CUSTOM CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;700;900&family=Bodoni+Moda:ital,wght@0,400;0,700;1,400&display=swap');

    /* BACKGROUND & TYPOGRAPHY */
    .stApp {
        background: linear-gradient(135deg, #FDFBF7 0%, #FFF5F5 100%);
        font-family: 'Montserrat', sans-serif;
        color: #1A1A1A;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Bodoni Moda', serif;
        color: #1A1A1A;
        font-weight: 700;
    }
    
    h1 {
        font-size: 3.5rem !important;
        text-transform: uppercase;
        background: -webkit-linear-gradient(45deg, #FF6B6B, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }

    /* SIDEBAR */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 2px solid #F0F0F0;
    }

    /* CARDS & CONTAINERS */
    .vibrant-card {
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(12px);
        border-radius: 20px;
        padding: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.5);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.07);
        transition: all 0.3s ease;
        margin-bottom: 20px;
    }
    .vibrant-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 45px 0 rgba(31, 38, 135, 0.1);
        border: 1px solid rgba(78, 205, 196, 0.5);
    }

    /* BUTTONS */
    .stButton>button {
        background: linear-gradient(90deg, #FF6B6B 0%, #FF8E53 100%);
        color: white;
        border: none;
        border-radius: 50px;
        padding: 0.8rem 2.5rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
        box-shadow: 0 4px 15px rgba(255, 107, 107, 0.4);
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(255, 107, 107, 0.6);
        background: linear-gradient(90deg, #FF8E53 0%, #FF6B6B 100%);
    }

    /* SHOPPING BUTTONS */
    .shop-btn {
        display: inline-block;
        padding: 10px 20px;
        margin: 5px;
        border-radius: 12px;
        text-decoration: none;
        font-weight: bold;
        transition: transform 0.2s;
        color: white !important;
        text-align: center;
        min-width: 100px;
    }
    .shop-amazon { background: linear-gradient(45deg, #FF9900, #FFC107); }
    .shop-myntra { background: linear-gradient(45deg, #E1306C, #FD1D1D); }
    .shop-ajio   { background: linear-gradient(45deg, #2C4152, #1A1A1A); }
    .shop-flipkart{ background: linear-gradient(45deg, #2874F0, #0056B3); }
    .shop-google { background: linear-gradient(45deg, #4285F4, #34A853); }
    .shop-zara   { background: linear-gradient(45deg, #000000, #434343); }
    .shop-meesho { background: linear-gradient(45deg, #8A2BE2, #DA70D6); } /* Meesho Purple */
    
    .shop-btn:hover {
        transform: scale(1.05);
        opacity: 0.9;
    }

    /* COLOR PALETTE */
    .color-swatch {
        width: 100px;
        height: 100px;
        border-radius: 50%;
        display: inline-block;
        margin: 10px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.1);
        border: 3px solid white;
    }
</style>
""", unsafe_allow_html=True)

# --- Helper Functions for Data Persistence ---

USERS_FILE = 'style_users.json'
HISTORY_FILE = 'style_history.json'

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

# --- Analysis Logic ---

def analyze_skin_tone(uploaded_file):
    try:
        image = Image.open(uploaded_file)
        img_array = np.array(image.convert('RGB'))
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(cascade_path)
        faces = face_cascade.detectMultiScale(img_bgr, 1.1, 4)

        if len(faces) == 0: return "Medium"

        x, y, w, h = faces[0]
        center_x, center_y = x + w//2, y + h//2
        crop_w, crop_h = w//5, h//5
        face_center = img_array[
            max(0, center_y-crop_h):min(img_array.shape[0], center_y+crop_h),
            max(0, center_x-crop_w):min(img_array.shape[1], center_x+crop_w)
        ]

        if face_center.size == 0: return "Medium"

        avg_color = np.mean(face_center, axis=(0,1))
        brightness = 0.299*avg_color[0] + 0.587*avg_color[1] + 0.114*avg_color[2]
        
        if brightness > 170: return "Fair"
        elif brightness > 120: return "Medium"
        elif brightness > 80: return "Olive"
        else: return "Deep"
            
    except Exception as e:
        return "Medium"

def get_color_palette(skin_tone):
    palettes = {
        "Fair": [
            {"name": "Soft Pink", "hex": "#FFB7B2"},
            {"name": "Lavender", "hex": "#E6E6FA"},
            {"name": "Mint Green", "hex": "#98FF98"},
            {"name": "Baby Blue", "hex": "#89CFF0"},
            {"name": "Coral", "hex": "#FF7F50"}
        ],
        "Medium": [
            {"name": "Mustard", "hex": "#FFDB58"},
            {"name": "Olive Green", "hex": "#808000"},
            {"name": "Beige", "hex": "#F5F5DC"},
            {"name": "Warm Red", "hex": "#DC143C"},
            {"name": "Teal", "hex": "#008080"}
        ],
        "Olive": [
            {"name": "Magenta", "hex": "#FF00FF"},
            {"name": "Emerald", "hex": "#50C878"},
            {"name": "Burnt Orange", "hex": "#CC5500"},
            {"name": "Navy Blue", "hex": "#000080"},
            {"name": "Cream", "hex": "#FFFDD0"}
        ],
        "Deep": [
            {"name": "Gold", "hex": "#FFD700"},
            {"name": "Royal Blue", "hex": "#4169E1"},
            {"name": "White", "hex": "#FFFFFF"},
            {"name": "Cobalt", "hex": "#0047AB"},
            {"name": "Fuchsia", "hex": "#FF00FF"}
        ]
    }
    return palettes.get(skin_tone, palettes["Medium"])

# --- Shopping Logic ---

def generate_shopping_links(query_item, gender, price_range, category=None):
    """
    Generates links for a single item with gender/price context.
    'category' can be used to refine search (e.g. 'Shoes', 'Top').
    """
    links = []
    
    # Keyword adjustment for prices
    price_keywords = {
        "High": "Premium luxury",
        "Medium": "", # Standard results
        "Low": "Cheap affordable under 500"
    }
    price_suffix = f" {price_keywords.get(price_range, '')}"
    
    # Contextual adjustments
    # If it's shoes/accessories, we might want to add skin tone context in the future, 
    # but for now, we focus on Gender + Item + Price.
    
    base_urls = {
        "Amazon": "https://www.amazon.in/s?k=",
        "Myntra": "https://www.myntra.com/",
        "Ajio": "https://www.ajio.com/search/?text=",
        "Flipkart": "https://www.flipkart.com/search?q=",
        "Google": "https://www.google.com/search?tbm=shop&q=",
        "Zara": "https://www.zara.com/in/en/search?searchTerm=",
        "Meesho": "https://www.meesho.com/search?q="
    }
    
    # Construct specific search terms
    # e.g. "Women Emerald Green Silk Shirt Premium luxury"
    search_term = f"{gender} {query_item} {price_suffix}".strip().replace(" ", "+")
    clean_term = f"{gender} {query_item}".strip().replace(" ", "+")
    
    # Myntra specific: "women-emerald-green-shirt"
    myntra_term = f"{gender}-{query_item}".replace(" ", "-").lower()

    # Amazon sorting params
    amazon_sort = "" 
    if price_range == "Low": amazon_sort = "&s=price-asc-rank"
    elif price_range == "High": amazon_sort = "&s=price-desc-rank"
    
    links.append({
        "item": query_item,
        "category": category,
        "amazon": base_urls["Amazon"] + search_term + amazon_sort,
        "myntra": base_urls["Myntra"] + myntra_term,
        "ajio": base_urls["Ajio"] + clean_term,
        "flipkart": base_urls["Flipkart"] + search_term,
        "google": base_urls["Google"] + search_term,
        "zara": base_urls["Zara"] + clean_term,
        "meesho": base_urls["Meesho"] + clean_term
    })
    return links

def generate_pinterest_link(hairstyle_query, gender):
    # Ensure gender is in the query for better results
    if gender.lower() not in hairstyle_query.lower():
        hairstyle_query = f"{gender} {hairstyle_query}"
        
    query = hairstyle_query.replace(" ", "%20")
    return f"https://www.pinterest.com/search/pins/?q={query}"

# --- AI Logic ---

def get_ai_advice(client, inputs):
    gender = inputs.get('gender', 'Unisex')
    skin_tone = inputs.get('skin_tone', 'Medium')
    price_range = inputs.get('price', 'Medium')
    
    system_prompt = f"""
    You are 'StyleSense', a high-end personal fashion stylist.
    User: {gender}, {skin_tone} skin tone.
    Budget: {price_range}.
    
    CRITICAL OUTPUT FORMAT:
    You must include two special sections at the very end.
    
    1. HAIRSTYLE_QUERY: Exact search term for the hairstyle (e.g. "Messy bun with curtain bangs").
    
    2. SHOPPING_KEYWORDS: 
    Top: [Specific Color + Fabric + Item]
    Bottom: [Specific Color + Cut + Item]
    Shoes: [Specific Color + Style]
    Accessory: [Specific Item]
    
    Example:
    SHOPPING_KEYWORDS:
    Top: Emerald Green Silk Shirt
    Bottom: Beige Chinos
    Shoes: Brown Loafers
    Accessory: Gold Watch
    """

    user_prompt = f"""
    Profile: {gender}, {skin_tone} Skin Tone.
    Occasion: {inputs.get('occasion', 'General')}
    Weather: {inputs.get('weather', 'Mild')}
    Style Vibe: {inputs.get('style', 'Chic')}
    Color Preference: {inputs.get('color_pref', 'Any')}
    
    Provide:
    1. **The Vibe Check**: Fun headline.
    2. **Color Palette Guidance**: 
       - Primary Color: [Hex Code]
       - Secondary Color: [Hex Code]
       - Accent Color: [Hex Code]
    3. **The fit**: Outfit breakdown.
    4. **Accessory Recommendations**: Earrings, Necklaces, Bracelets, Watches.
    5. **Hairstyle**:
       - Name:
       - Why it works:
    6. **Why it Works**: For {skin_tone} skin.
    
    End with HAIRSTYLE_QUERY and SHOPPING_KEYWORDS.
    """

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            max_tokens=1500,
            top_p=1,
            stop=None,
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"

def get_mixer_advice(client, inputs):
    gender = inputs.get('gender', 'Unisex')
    skin_tone = inputs.get('skin_tone', 'Medium')
    price_range = inputs.get('price', 'Medium')
    user_item = inputs.get('item', '')
    
    system_prompt = f"""
    You are 'StyleSense', a creative fashion stylist.
    The user has ONE item: "{user_item}".
    Your goal: Build a COMPLETE outfit around this item.
    User: {gender}, {skin_tone} skin tone.
    Budget: {price_range}.
    
    CRITICAL OUTPUT FORMAT (Same as Curator):
    Include these at the end:
    1. HAIRSTYLE_QUERY: [Gender] [Style]
    2. SHOPPING_KEYWORDS:
    Top: [Item to buy]
    Bottom: [Item to buy] (If user item is bottom, suggest distinct style or 'None')
    Shoes: [Item to buy]
    Accessory: [Item to buy]
    
    If the user's item is a Top, do not suggest purchasing another Top unless it's a layer.
    """

    user_prompt = f"""
    I have this item: "{user_item}".
    Build a look around it.
    Profile: {gender}, {skin_tone} Skin Tone.
    Style Vibe: {inputs.get('style', 'Chic')}
    Occasion: {inputs.get('occasion', 'General')}
    
    Provide:
    1. **The Match**: Why this outfit works with the "{user_item}".
    2. **Outfit Components**: What to wear with it.
    3. **Color Palette**: Hex codes that match the item.
    4. **Styling Tip**: How to wear it confidently.
    
    End with HAIRSTYLE_QUERY and SHOPPING_KEYWORDS.
    """

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            max_tokens=1500,
            top_p=1,
            stop=None,
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"

# --- Page: Home ---
def show_home():
    st.markdown("<h1 style='text-align: center; font-size: 4rem;'>✨ STYLESENSE ✨</h1>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center; color: #666;'>Your Ultimate AI Fashion Companion</h3>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="vibrant-card">', unsafe_allow_html=True)
        st.subheader("📸 Skin Analysis")
        st.write("Upload a selfie to discover your unique skin tone and get personalized color recommendations.")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="vibrant-card">', unsafe_allow_html=True)
        st.subheader("🎨 Color Palette")
        st.write("Explore curated color palettes that enhance your natural glow.")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="vibrant-card">', unsafe_allow_html=True)
        st.subheader("🤖 The Curator")
        st.write("Get AI-powered outfit recommendations for any occasion, budget, and style.")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="vibrant-card">', unsafe_allow_html=True)
        st.subheader("📂 Lookbook Archive")
        st.write("Save your favorite looks and revisit them anytime.")
        st.markdown('</div>', unsafe_allow_html=True)

# --- Page: Skin Analysis ---
def show_skin_analysis():
    st.header("📸 AI Skin Tone Analysis")
    st.markdown('<div class="vibrant-card">', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload a clear selfie (natural lighting is best)", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file:
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(uploaded_file, caption="Your Photo", width=300)
        
        with col2:
            with st.spinner("Analyzing your glow..."):
                tone = analyze_skin_tone(uploaded_file)
                st.success(f"**Detected Skin Tone: {tone}**")
                st.write(f"We've detected a beautiful **{tone}** complexion. This will help us curate the perfect colors for you!")
                
                # Save to session state for other pages
                st.session_state['detected_skin_tone'] = tone
    else:
        st.info("Upload a photo to get started!")
    st.markdown('</div>', unsafe_allow_html=True)

# --- Page: Color Palette ---
def show_color_palette():
    st.header("🎨 Your Personal Color Palette")
    
    tone = st.session_state.get('detected_skin_tone', 'Medium')
    
    # Allow manual override
    tone = st.selectbox("Select Skin Tone (or use detected)", ["Fair", "Medium", "Olive", "Deep"], index=["Fair", "Medium", "Olive", "Deep"].index(tone))
    st.session_state['detected_skin_tone'] = tone
    
    palette = get_color_palette(tone)
    
    st.markdown(f"### Best Colors for {tone} Skin")
    st.markdown('<div class="vibrant-card">', unsafe_allow_html=True)
    
    cols = st.columns(len(palette))
    for idx, color in enumerate(palette):
        with cols[idx]:
            st.markdown(f"""
            <div class="color-swatch" style="background-color: {color['hex']};"></div>
            <p style="text-align: center; font-weight: bold;">{color['name']}</p>
            <p style="text-align: center; font-size: 0.8rem;">{color['hex']}</p>
            """, unsafe_allow_html=True)
            
    st.markdown("---")
    st.write("**Style Tip:** Use these colors near your face (tops, scarves, earrings) to make your skin glow!")
    st.markdown('</div>', unsafe_allow_html=True)

# --- Page: Curator ---
def show_curator():
    st.header("🤖 The Curator")
    st.markdown("### Tell us about the event")
    
    api_key = os.getenv("GROQ_API_KEY")
    client = Groq(api_key=api_key) if api_key else None
    
    with st.form("style_form"):
        c1, c2 = st.columns(2)
        with c1:
            gender = st.selectbox("I am styling for", ["Female", "Male", "Non-Binary"])
            skin_tone = st.session_state.get('detected_skin_tone', 'Medium')
            st.write(f"**Skin Tone:** {skin_tone}")
            
            occasion_type = st.selectbox("Occasion", 
                ["Casual Day Out", "Party / Clubbing", "Marriage / Wedding", "Office / Formal", "Date Night", "Festival / Traditional", "Travel / Vacation", "Gym / Activewear", "Other"])
            if occasion_type == "Other":
                occasion = st.text_input("Specify Occasion")
            else:
                occasion = occasion_type
                
            price_range = st.select_slider("Budget / Price Range", options=["Low", "Medium", "High"], value="Medium")

        with c2:
            style = st.selectbox("Style Aesthetic", ["Classic", "Modern", "Boho", "Streetwear", "Glam", "Minimalist", "Old Money", "Y2K"])
            weather = st.select_slider("Weather", options=["Cold", "Cool", "Mild", "Warm", "Hot"], value="Mild")
            color_pref = st.text_input("Preferred Colors (Optional)", placeholder="e.g. Blue, Pastel")

        submitted = st.form_submit_button("✨ GET STYLED ✨", use_container_width=True)
    
    if submitted:
        if not client: st.error("API Key Missing"); st.stop()
        
        with st.spinner("Curating your perfect look..."):
            inputs = {
                "gender": gender, 
                "skin_tone": skin_tone,
                "occasion": occasion, 
                "weather": weather,
                "style": style,
                "color_pref": color_pref,
                "price": price_range
            }
            result = get_ai_advice(client, inputs)
            
            # Parsing logic
            advice = result.split("HAIRSTYLE_QUERY:")[0]
            temp = result.split("HAIRSTYLE_QUERY:")
            
            hair_query = ""
            shopping_items = {}
            
            if len(temp) > 1:
                meta_parts = temp[1].split("SHOPPING_KEYWORDS:")
                hair_query = meta_parts[0].strip()
                
                if len(meta_parts) > 1:
                    # Parse line by line for categories
                    lines = meta_parts[1].strip().split('\n')
                    for line in lines:
                        if ':' in line:
                            key, val = line.split(':', 1)
                            key = key.strip().lower() # top, bottom, shoes, accessory
                            val = val.strip()
                            if val:
                                shopping_items[key] = val

            # Display Results
            st.markdown('<div class="vibrant-card">', unsafe_allow_html=True)
            st.markdown(advice)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Interactive Section
            st.markdown("### 👀 VISUALIZE & SHOP")
            col_a, col_b = st.columns([1, 1.5])
            
            with col_a:
                if hair_query:
                    st.markdown('<div class="vibrant-card">', unsafe_allow_html=True)
                    st.markdown(f"#### 💇‍♀️ Hairstyle Inspiration")
                    # Pinterest link with Gender Context
                    st.markdown(f"**Search:** *{gender} {hair_query}*")
                    p_link = generate_pinterest_link(hair_query, gender)
                    st.markdown(f'<a href="{p_link}" target="_blank" class="shop-btn shop-pinterest" style="width:100%;">See {gender} Styles</a>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)
            
            with col_b:
                if shopping_items:
                    st.markdown('<div class="vibrant-card">', unsafe_allow_html=True)
                    st.markdown(f"#### 🛍️ Curated Shopping List ({price_range})")
                    
                    # Order matters for display
                    categories = ["top", "bottom", "shoes", "accessory"]
                    found_items = False
                    
                    for cat in categories:
                        if cat in shopping_items:
                            found_items = True
                            item_name = shopping_items[cat]
                            # Generate distinct links for this item
                            links = generate_shopping_links(item_name, gender, price_range, category=cat.capitalize())
                            
                            st.markdown(f"**{cat.capitalize()}: {item_name}**")
                            # Display buttons for this item
                            for link in links:
                                st.markdown(f"""
                                <div style="margin-bottom: 15px;">
                                    <a href="{link['amazon']}" target="_blank" class="shop-btn shop-amazon">Amazon</a>
                                    <a href="{link['myntra']}" target="_blank" class="shop-btn shop-myntra">Myntra</a>
                                    <a href="{link['flipkart']}" target="_blank" class="shop-btn shop-flipkart">Flipkart</a>
                                    <a href="{link['zara']}" target="_blank" class="shop-btn shop-zara">Zara</a>
                                </div>
                                """, unsafe_allow_html=True)
                    
                    if not found_items:
                        st.info("No specific shopping items found in AI response.")
                        
                    st.markdown('</div>', unsafe_allow_html=True)
            
            # Save to history
            history_entry = {
                "user": st.session_state.user,
                "date": str(datetime.now().strftime("%Y-%m-%d %H:%M")),
                "occasion": occasion,
                "style": style,
                "advice": advice[:200] + "..."
            }
            save_to_history(history_entry)

def save_to_history(entry):
    history = load_data(HISTORY_FILE)
    history.append(entry)
    save_data(HISTORY_FILE, history)

# --- Page: Wardrobe Mixer ---
def show_mixer():
    st.header("🛍️ Wardrobe Mixer")
    st.markdown("### Build an outfit around one item")
    
    api_key = os.getenv("GROQ_API_KEY")
    client = Groq(api_key=api_key) if api_key else None
    
    col1, col2 = st.columns(2)
    with col1:
        user_item = st.text_input("I have this item:", placeholder="e.g. Neon Green Skirt, White Sneakers")
        mixer_gender = st.selectbox("I am styling for", ["Female", "Male", "Unisex"], key="mixer_gender")
        mixer_occasion = st.selectbox("Occasion for this look", ["Casual", "Party", "Formal", "Date", "Travel"], key="mixer_occ")
    with col2:
        mixer_style = st.selectbox("Style Vibe", ["Modern", "Boho", "Streetwear", "Minimalist", "Glam"], key="mixer_style")
        mixer_price = st.select_slider("Budget for new items", options=["Low", "Medium", "High"], value="Medium", key="mixer_price")
        
    if st.button("🎨 STYLE IT FOR ME", use_container_width=True):
        if not user_item:
            st.warning("Please tell me what item you have!")
        elif not client: 
            st.error("API Key Missing")
        else:
            with st.spinner(f"Styling your {user_item}..."):
                inputs = {
                    "item": user_item,
                    "gender": mixer_gender, 
                    "skin_tone": st.session_state.get('detected_skin_tone', 'Medium'),
                    "occasion": mixer_occasion,
                    "style": mixer_style,
                    "price": mixer_price
                }
                result = get_mixer_advice(client, inputs)
                
                # Parsing logic (Reused)
                advice = result.split("HAIRSTYLE_QUERY:")[0]
                temp = result.split("HAIRSTYLE_QUERY:")
                
                hair_query = ""
                shopping_items = {}
                
                if len(temp) > 1:
                    meta_parts = temp[1].split("SHOPPING_KEYWORDS:")
                    hair_query = meta_parts[0].strip()
                    if len(meta_parts) > 1:
                        lines = meta_parts[1].strip().split('\n')
                        for line in lines:
                            if ':' in line:
                                key, val = line.split(':', 1)
                                key = key.strip().lower()
                                val = val.strip()
                                if val and val.lower() != 'none':
                                    shopping_items[key] = val

                # Display
                st.markdown('<div class="vibrant-card">', unsafe_allow_html=True)
                st.markdown(advice)
                st.markdown('</div>', unsafe_allow_html=True)
                
                st.markdown("### 👀 COMPLETE THE LOOK")
                col_a, col_b = st.columns([1, 1.5])
                
                with col_a:
                    if hair_query:
                        st.markdown('<div class="vibrant-card">', unsafe_allow_html=True)
                        st.markdown(f"#### 💇‍♀️ Hairstyle Match")
                        st.markdown(f"**Search:** *{mixer_gender} {hair_query}*")
                        p_link = generate_pinterest_link(hair_query, mixer_gender) 
                        st.markdown(f'<a href="{p_link}" target="_blank" class="shop-btn shop-pinterest" style="width:100%;">See {mixer_gender} Styles</a>', unsafe_allow_html=True)
                        st.markdown('</div>', unsafe_allow_html=True)
                
                with col_b:
                    if shopping_items:
                        st.markdown('<div class="vibrant-card">', unsafe_allow_html=True)
                        st.markdown(f"#### 🛍️ Buy Matching Pieces ({mixer_price})")
                        
                        categories = ["top", "bottom", "shoes", "accessory"]
                        found_items = False
                        
                        for cat in categories:
                            if cat in shopping_items:
                                found_items = True
                                item_name = shopping_items[cat]
                                links = generate_shopping_links(item_name, mixer_gender, mixer_price, category=cat.capitalize())
                                
                                st.markdown(f"**{cat.capitalize()}: {item_name}**")
                                for link in links:
                                    st.markdown(f"""
                                    <div style="margin-bottom: 15px;">
                                        <a href="{link['amazon']}" target="_blank" class="shop-btn shop-amazon">Amazon</a>
                                        <a href="{link['myntra']}" target="_blank" class="shop-btn shop-myntra">Myntra</a>
                                        <a href="{link['flipkart']}" target="_blank" class="shop-btn shop-flipkart">Flipkart</a>
                                    </div>
                                    """, unsafe_allow_html=True)
                        
                        if not found_items:
                            st.info("The AI suggests using items you might already have!")
                            
                        st.markdown('</div>', unsafe_allow_html=True)
                        
                # Save to History
                save_to_history({
                    "user": st.session_state.user,
                    "date": str(datetime.now().strftime("%Y-%m-%d %H:%M")),
                    "occasion": f"Mixer: {user_item}",
                    "style": mixer_style,
                    "advice": advice[:200] + "..."
                })

# --- Page: Archive ---
def show_archive():
    st.header("📂 Lookbook Archive")
    history = load_data(HISTORY_FILE)
    
    # Filter by user
    user_history = [h for h in history if h.get('user') == st.session_state.user]
    
    if not user_history:
        st.info("No past looks found. Go to 'The Curator' to start styling!")
        return

    for item in reversed(user_history):
        with st.expander(f"{item.get('occasion', 'Look')} - {item.get('date', '')}"):
            st.write(f"**Style:** {item.get('style', 'N/A')}")
            st.write(item.get('advice', ''))

# --- Page: About ---
def show_about():
    st.header("ℹ️ About StyleSense")
    st.markdown('<div class="vibrant-card">', unsafe_allow_html=True)
    st.markdown("""
    **StyleSense** is your intelligent fashion companion, designed to help you look your best effortlessly.
    
    ### 🌟 Features
    - **Skin Tone Analysis**: Advanced computer vision to detect your unique tone.
    - **Color Theory**: Curated palettes that harmonize with your complexion.
    - **AI Stylist**: Generative AI that understands trends, fabrics, and occasions.
    - **Smart Shopping**: Integrated search for Amazon, Flipkart, Myntra, Meesho, and more.
    
    ### 💡 How to Use
    1. Go to **Skin Analysis** to set your profile.
    2. Check **Color Palette** for quick tips.
    3. Use **The Curator** for full outfit planning.
    
    Built with ❤️ using Python, Streamlit, and Llama 3.
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# --- Main Application Logic ---

def main():
    init_db()
    
    if 'user' not in st.session_state:
        st.session_state.user = None
    
    # Sidebar
    with st.sidebar:
        st.title("✨ STYLESENSE")
        st.markdown("**Your AI Fashion Bestie.**")
        
        if st.session_state.user:
            st.success(f"Hi, {st.session_state.user}! 💖")
            
            # Navigation
            selected_page = st.radio("Navigate", 
                ["Home", "Skin Analysis", "Color Palette", "The Curator", "Wardrobe Mixer", "Archive", "About"],
                label_visibility="collapsed"
            )
            
            st.markdown("---")
            if st.button("Log Out"):
                st.session_state.user = None
                st.rerun()
        else:
            show_login_sidebar()
            selected_page = "Home" # Default when not logged in

    # Routing
    if not st.session_state.user:
        # If not logged in, show login page as main content or restricted home
        st.info("Please Log In from the sidebar to access all features!")
        show_home() # Show home preview
    else:
        if selected_page == "Home": show_home()
        elif selected_page == "Skin Analysis": show_skin_analysis()
        elif selected_page == "Color Palette": show_color_palette()
        elif selected_page == "The Curator": show_curator()
        elif selected_page == "Wardrobe Mixer": show_mixer()
        elif selected_page == "Archive": show_archive()
        elif selected_page == "About": show_about()

def show_login_sidebar():
    st.subheader("Login / Join")
    tab1, tab2 = st.tabs(["LOGIN", "JOIN"])
    users = load_data(USERS_FILE)

    with tab1:
        login_user = st.text_input("Username", key="login_user")
        login_pass = st.text_input("Password", type="password", key="login_pass")
        if st.button("ENTER", use_container_width=True):
            if login_user in users and check_password(users[login_user], login_pass):
                st.session_state.user = login_user
                st.rerun()
            else:
                st.error("Invalid!")

    with tab2:
        new_user = st.text_input("Username", key="new_user")
        new_pass = st.text_input("Password", type="password", key="new_pass")
        if st.button("JOIN", use_container_width=True):
            if new_user in users:
                st.error("Taken!")
            elif new_user:
                users[new_user] = hash_password(new_pass)
                save_data(USERS_FILE, users)
                st.success("Joined! Log in now.")

if __name__ == "__main__":
    main()


