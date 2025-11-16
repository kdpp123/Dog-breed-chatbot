# app.py
import streamlit as st
import pandas as pd
import numpy as np
import base64  # For background image
import os
import streamlit.components.v1 as components  # For auto-focus
from sklearn.metrics.pairwise import cosine_similarity
import random
import re

# Try to import rapidfuzz for fuzzy matching in notes (optional but recommended)
try:
    from rapidfuzz import fuzz
    def is_similar(a, b, thresh=70):
        return fuzz.partial_ratio(a.lower(), b.lower()) >= thresh
except Exception:
    def is_similar(a, b, thresh=70):
        a = a.lower().strip()
        b = b.lower().strip()
        return (b in a) or (a in b)

# -------------------------
# Config / Data loading
# -------------------------
DATA_DIR = "data"
IMAGE_DATASET_DIR = "Dog-Breeds-Dataset"
BG_IMAGE_PATH = "images/dog_background.jpg"

if not os.path.exists(os.path.join(DATA_DIR, "clean_breed_traits.csv")):
    st.error("Data files not found. Please ensure 'data/clean_breed_traits.csv' exists.")
    st.stop()

breed_data = pd.read_csv(os.path.join(DATA_DIR, "clean_breed_traits.csv"))
breed_data["Breed"] = breed_data["Breed"].astype(str)

AFF_TRAIT_KEY = 'Affectionate With Family'

# -------------------------
# Helper functions
# -------------------------
def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

def apply_custom_theme(png_file):
    primary_color = "#8D6E63"
    background_color = "#FAF9F6"
    secondary_bg_color = "#F0EBE3"
    text_color = "#4E342E"
    bin_str = get_base64_of_bin_file(png_file)
    page_theme_css = f'''
    <style>
    [data-testid="stAppViewContainer"] {{
        background-image: url("data:image/jpg;base64,{bin_str}");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    [data-testid="stBlockContainer"] {{
        background-color: {secondary_bg_color};
        border-radius: 10px;
        padding: 2rem 1rem;
        color: {text_color};
    }}
    [data-testid="stSidebar"] {{
        background-color: {secondary_bg_color};
    }}
    body, .stApp, h1, h2, h3, h4, h5, h6, p, .stMarkdown, label {{
        color: {text_color};
    }}
    h1, h2, h3 {{
        color: {primary_color};
    }}
    .stButton > button {{
        background-color: {primary_color};
        color: #FFFFFF !important;
        border: none;
    }}
    .stButton > button:hover {{
        background-color: #6D4C41;
    }}
    .stProgress > div > div > div > div {{
        background-color: {primary_color};
    }}
    .stTextInput > div > div > input {{
        background-color: #FFFFFF;
        color: {text_color};
        border: 1px solid {primary_color};
        font-size: 1.1rem;
    }}
    .stMarkdown p {{
        font-size: 1.2rem;
    }}
    .stTextInput label {{
        font-size: 1.1rem;
    }}
    </style>
    '''
    st.markdown(page_theme_css, unsafe_allow_html=True)

# -----------------------------------------------------------------
# ✨ START OF UPDATED SECTION ✨
# -----------------------------------------------------------------

# Improved notes parser & preference combiner
def parse_notes_to_adjustments(notes: str, available_traits: list):
    """
    Parse free-form notes into explicit trait adjustments.
    Returns a dict: { trait_name: (value, confidence_weight) }
    confidence_weight: numeric weight (higher -> stronger override)
    """
    n = notes.lower().strip()
    adjustments = {}

    # Helper to apply an adjustment with confidence merging
    def apply_adj(trait, val, weight):
        if trait not in available_traits:
            return
        prev = adjustments.get(trait)
        if prev is None:
            adjustments[trait] = (int(val), float(weight))
        else:
            # merge weighted average of values and sum weights
            prev_val, prev_w = prev
            new_val = round((prev_val * prev_w + int(val) * weight) / (prev_w + weight))
            adjustments[trait] = (int(new_val), prev_w + weight)

    # Normalize punctuation
    text = re.sub(r"[^\w\s']", " ", n)

    # Detect explicit "I want / I need / must" phrases -> strong weight
    strong_phrases = r"\b(i want|i'd like|i would like|i need|must|must have|i need a|i want a|i'd love|i would love)\b"
    strong_present = re.search(strong_phrases, text)

    # Priority mapping: keywords -> (trait_name, desired_value_if_positive, desired_value_if_negative)
    # Values are on 1-5 scale consistent with your CSV.
    keyword_map = {
        # Shedding / fur
        ("not furry", "not furry", "no fur", "no furry", "not hairy", "no hair"): ("Shedding Level", 1),
        ("furry", "fluffy", "long coat", "hairy", "sheds a lot", "sheds"): ("Shedding Level", 5),
        ("hypoallergenic", "non shedding", "no shed"): ("Shedding Level", 1),

        # Protective / guard
        ("protect", "protective", "guard", "watchdog", "protect me", "protective dog"): ("Watchdog/Protective Nature", 5),
        ("not protective", "not a guard", "not guard"): ("Watchdog/Protective Nature", 1),

        # Barking
        ("quiet", "no bark", "doesn't bark", "not bark", "silent"): ("Barking Level", 1),
        ("barks", "noisy", "loud", "vocal"): ("Barking Level", 5),

        # Energy
        ("calm", "chill", "lazy", "relaxed", "chubby"): ("Energy Level", 1),
        ("energetic", "active", "runs", "likes to run", "high energy"): ("Energy Level", 5),

        # Trainability / smart
        ("smart", "trainable", "easy to train", "clever"): ("Trainability Level", 5),
        ("independent", "stubborn", "hard to train"): ("Trainability Level", 2),

        # Good with kids/dogs
        ("good with kids", "kid friendly", "child friendly", "good with children"): ("Good With Young Children", 5),
        ("not good with kids", "not good with children", "no kids"): ("Good With Young Children", 1),
        ("good with dogs", "gets along with dogs", "plays with other dogs"): ("Good With Other Dogs", 5),
        ("not good with dogs", "aggressive with other dogs"): ("Good With Other Dogs", 1),

        # Adaptability / living situation
        ("apartment", "apt", "flat", "studio", "small space"): ("Adaptability Level", 5),
        # ** ADDED size-related keywords **
        ("tiny", "small", "small dog", "mini", "miniature", "toy breed"): ("Adaptability Level", 5),
        ("large", "large house", "yard", "needs space", "farm", "big", "big dog", "giant"): ("Adaptability Level", 1),

        # Affection
        # ** ADDED "cute" **
        ("cuddle", "cuddly", "affectionate", "loves attention", "family", "cute", "adorable"): (AFF_TRAIT_KEY, 5),
        ("independent", "not affectionate", "aloof"): (AFF_TRAIT_KEY, 1),

        # Playfulness
        ("playful", "play", "fetch", "energetic and playful"): ("Playfulness Level", 5),
        ("serious", "not playful", "calm play"): ("Playfulness Level", 2),

        # Grooming frequency hints
        ("low maintenance", "easy groom", "low groom"): ("Coat Grooming Frequency", 1),
        ("needs grooming", "groom often", "high maintenance"): ("Coat Grooming Frequency", 5),

        # Mental stimulation
        ("needs puzzles", "smart toys", "mental stimulation", "brain games"): ("Mental Stimulation Needs", 5),
    }

    # First pass: direct phrase detection
    for keys, (trait, val) in keyword_map.items():
        for k in keys if isinstance(keys, tuple) else (keys,):
            if k in text:
                # determine weight: exact explicit phrasing -> higher weight
                # ** INCREASED base weights from 2.0/3.0 to 2.5/4.0 **
                weight = 4.0 if re.search(strong_phrases, text) else 2.5
                apply_adj(trait, val, weight)

    # Second pass: generic single-word detection and negation handling
    single_map = {
        "furry": ("Shedding Level", 5),
        "hypoallergenic": ("Shedding Level", 1),
        "protective": ("Watchdog/Protective Nature", 5),
        "quiet": ("Barking Level", 1),
        "loud": ("Barking Level", 5),
        "active": ("Energy Level", 5),
        "calm": ("Energy Level", 1),
        "trainable": ("Trainability Level", 5),
        "stubborn": ("Trainability Level", 2),
        "apartment": ("Adaptability Level", 5),
        "yard": ("Adaptability Level", 1),
        "cuddly": (AFF_TRAIT_KEY, 5),
        "affectionate": (AFF_TRAIT_KEY, 5),
        "aloof": (AFF_TRAIT_KEY, 1),
        # ** ADDED new keywords for negation handling **
        "tiny": ("Adaptability Level", 5),
        "small": ("Adaptability Level", 5),
        "big": ("Adaptability Level", 1),
        "large": ("Adaptability Level", 1),
        "cute": (AFF_TRAIT_KEY, 5),
    }

    # detect phrase-level negation like "not X" or "no X"
    neg_pattern = re.compile(r"\b(no|not|don't|do not|without|never)\b\s+(?P<kw>\w+)")
    for m in neg_pattern.finditer(text):
        kw = m.group("kw")
        if kw in single_map:
            trait, pos_val = single_map[kw]
            # flip value: if pos_val is 5 (want high), negation -> want low (1)
            flipped = 1 if pos_val >= 4 else 5 if pos_val <= 2 else 3
            # ** INCREASED negation weight from 3.0 to 4.0 **
            apply_adj(trait, flipped, 4.0)

    # detect positive single keywords
    for kw, (trait, val) in single_map.items():
        if re.search(rf"\b{re.escape(kw)}\b", text):
            # ** INCREASED base weight from 2.0 to 2.5 **
            apply_adj(trait, val, 2.5)

    # special-case patterns with multiple words and natural language
    if "protect" in text or "protect me" in text or "watchdog" in text:
        # ** INCREASED weight from 3.0 to 4.0 **
        apply_adj("Watchdog/Protective Nature", 5, 4.0)
    if "scare" in text and "protect" in text:
        apply_adj("Watchdog/Protective Nature", 5, 4.0)

    # ** THIRD PASS: HIGH-PRIORITY OVERRIDES **
    # Give maximum weight to deal-breaker words. This will heavily
    # influence the weighted average against the base answers.
    if re.search(r"\b(no shedding|no shed|non shedding|hypoallergenic)\b", text):
        apply_adj("Shedding Level", 1, 5.0) # Max weight
        
    if re.search(r"\b(tiny|small|mini|toy dog|teacup)\b", text):
        apply_adj("Adaptability Level", 5, 5.0) # Max weight
        
    if re.search(r"\b(large|big|giant|huge)\b", text):
        apply_adj("Adaptability Level", 1, 5.0) # Max weight

    return adjustments

# -----------------------------------------------------------------
# ✨ END OF UPDATED SECTION ✨
# -----------------------------------------------------------------


def adjust_preferences_from_notes_weighted(notes: str, base_prefs: dict, available_traits: list):
    """
    Returns a new preferences dict that merges base_prefs and note-derived preferences.
    Uses weighted averaging so notes can override base when confidence is high.
    """
    note_adj = parse_notes_to_adjustments(notes or "", available_traits)

    final = base_prefs.copy()
    # base weight for original answers
    BASE_WEIGHT = 1.0 # Keep this at 1.0; we increased the note weights instead

    for trait in available_traits:
        base_val = int(base_prefs.get(trait, 3))
        if trait in note_adj:
            note_val, note_weight = note_adj[trait]
            # The note_weight (e.g., 5.0 for "tiny") will now
            # dominate the BASE_WEIGHT (1.0)
            combined = round((base_val * BASE_WEIGHT + note_val * note_weight) / (BASE_WEIGHT + note_weight))
            # clamp between 1 and 5
            combined = max(1, min(5, int(combined)))
            final[trait] = combined
        else:
            final[trait] = base_val
    return final

def interpret_yes_no_answer(ans: str):
    if ans is None:
        return None
    ans = ans.lower().strip()
    yes_keywords = ["yes", "y", "yeah", "yep", "sure", "of course", "have", "true"]
    no_keywords = ["no", "n", "nope", "nah", "not", "none", "don't", "dont"]
    for y in yes_keywords:
        if is_similar(ans, y): return True
    for no in no_keywords:
        if is_similar(ans, no): return False
    return None

def interpret_home_answer(ans: str):
    s = ans.lower()
    if any(is_similar(s, w) for w in ["apartment", "apt", "flat", "studio", "condo"]):
        return "apartment"
    if any(is_similar(s, w) for w in ["large house", "farm", "villa", "big house", "yard", "garden"]):
        return "large"
    return "house"

def get_closest_image_for_breed(breed_name):
    dataset_path = IMAGE_DATASET_DIR
    if not os.path.exists(dataset_path):
        return None
    search_name = breed_name.lower().replace(" ", "_")
    all_folders = [f for f in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, f))]
    for folder in all_folders:
        normalized_folder = folder.lower().replace(" ", "_")
        if search_name == normalized_folder or is_similar(normalized_folder, breed_name, thresh=80):
            folder_path = os.path.join(dataset_path, folder)
            imgs = [f for f in os.listdir(folder_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            if imgs:
                return os.path.join(folder_path, random.choice(imgs))
    return None

def preference_summary_text(pref_vector):
    e = pref_vector.get("Energy Level", 3)
    a = pref_vector.get("Adaptability Level", 3)
    t = pref_vector.get("Trainability Level", 3)
    msgs = []
    if e >= 4: msgs.append("active")
    elif e <= 2: msgs.append("calm")
    else: msgs.append("moderately active")
    
    # ** Updated to reflect size proxy **
    if a >= 5: msgs.append("very adaptable (good for apartments or small spaces)")
    elif a == 4: msgs.append("adaptable")
    elif a <= 2: msgs.append("needs space (better for a large home)")
    else: msgs.append("balanced")

    if t >= 4: msgs.append("trainable")
    else: msgs.append("independent")
    if pref_vector.get("Good With Young Children", 3) > 3: msgs.append("family-friendly")
    if pref_vector.get("Good With Other Dogs", 3) > 3: msgs.append("social")
    if pref_vector.get(AFF_TRAIT_KEY, 3) > 3: msgs.append("cuddly")
    if pref_vector.get("Barking Level", 3) <= 2: msgs.append("quiet")
    description = ", ".join(msgs)
    return f"Based on your answers, you’d likely enjoy an {description} dog — happy puppy hunting! 🐾"

def generate_breed_explanation(breed_row, user_prefs, notes: str, available_traits: list):
    explanations = []
    explained_traits = set()
    notes_lower = (notes or "").lower().strip()

    def get_desc(trait_name, value):
        value = int(value)
        if trait_name == "Energy Level":
            return {1: "very calm", 2: "calm", 3: "balanced", 4: "energetic", 5: "very energetic"}.get(value, "moderate")
        if trait_name == "Barking Level":
            return {1: "very quiet", 2: "quiet", 3: "moderate", 4: "vocal", 5: "very vocal"}.get(value, "moderate")
        if trait_name == "Trainability Level":
            return {1: "very independent", 2: "independent", 3: "agreeable", 4: "eager to please", 5: "highly trainable"}.get(value, "agreeable")
        if trait_name == "Watchdog/Protective Nature":
            return {1: "friendly to all", 2: "polite", 3: "somewhat watchful", 4: "protective", 5: "a natural guardian"}.get(value, "polite")
        if trait_name == "Playfulness Level":
            return {1: "very serious", 2: "calm", 3: "moderate", 4: "playful", 5: "highly playful"}.get(value, "moderate")
        if trait_name == AFF_TRAIT_KEY:
            return {1: "very independent", 2: "independent", 3: "moderately affectionate", 4: "affectionate", 5: "highly affectionate"}.get(value, "affectionate")
        if trait_name == "Adaptability Level":
            return {1: "needs space", 2: "needs a house", 3: "adaptable", 4: "very adaptable", 5: "great for apartments"}.get(value, "adaptable")
        if trait_name == "Shedding Level":
            return {1: "a very low shedder", 2: "a low shedder", 3: "a moderate shedder", 4: "a heavy shedder", 5: "a very heavy shedder"}.get(value, "a moderate shedder")
        return f"a level {value}/5"

    # explain things explicitly mentioned in notes first
    note_trait_map = {
        # ** ADDED size/cuteness keywords **
        "tiny": ("Adaptability Level", "tiny/small"),
        "small": ("Adaptability Level", "tiny/small"),
        "apartment": ("Adaptability Level", "apartment-friendly"),
        "large": ("Adaptability Level", "large"),
        "big": ("Adaptability Level", "large"),
        "cute": (AFF_TRAIT_KEY, "cute/cuddly"),
        "cuddly": (AFF_TRAIT_KEY, "cuddly"),
        "quiet": ("Barking Level", "quiet"),
        "bark": ("Barking Level", "vocal"),
        "playful": ("Playfulness Level", "playful"),
        "fetch": ("Playfulness Level", "playful"),
        "protect": ("Watchdog/Protective Nature", "protective"),
        "protective": ("Watchdog/Protective Nature", "protective"),
        "smart": ("Trainability Level", "smart"),
        "train": ("Trainability Level", "smart"),
        "no shed": ("Shedding Level", "low-shedding"),
        "hypoallergenic": ("Shedding Level", "low-shedding"),
        "calm": ("Energy Level", "calm"),
        "energetic": ("Energy Level", "energetic"),
    }

    for keyword, (trait, context) in note_trait_map.items():
        if keyword in notes_lower and trait in available_traits and trait not in explained_traits:
            breed_val = int(breed_row[trait])
            desc = get_desc(trait, breed_val)
            user_val = user_prefs.get(trait, 3)
            # Check if the user's *final* weighted preference matches the dog
            if abs(user_val - breed_val) <= 1:
                explanations.append(f"You mentioned **{context}**, and this breed is **{desc}** (Level: {breed_val}/5) — a great match for this preference.")
            # Special case: user wants 5, dog is 4 (or vice-versa)
            elif (user_val >= 4 and breed_val >= 4) or (user_val <= 2 and breed_val <= 2):
                 explanations.append(f"You mentioned **{context}**, and this breed is **{desc}**, which is a good fit.")
            else:
                explanations.append(f"You mentioned **{context}**, but this breed is **{desc}**; it may not perfectly match that single note but scores well elsewhere.")
            explained_traits.add(trait)

    # now add top matching traits (delta <=1)
    strong_prefs = []
    for trait, user_val in user_prefs.items():
        if trait in available_traits and trait not in explained_traits:
            if user_val != 3: # Only explain traits the user had an opinion on
                breed_val = int(breed_row[trait])
                delta = abs(user_val - breed_val)
                strong_prefs.append((delta, trait, breed_val, user_val))
                
    strong_prefs.sort(key=lambda x: x[0]) # Sort by smallest delta
    
    for delta, trait, breed_val, user_val in strong_prefs:
        if len(explanations) >= 3:
            break
        # Only explain if it's a good match (delta <= 1) OR
        # if it's a very strong preference (user_val 1 or 5) and the match is close (delta <= 2)
        if delta <= 1 or (user_val in (1,5) and delta <= 2):
            desc = get_desc(trait, breed_val)
            context_map = {
                "Energy Level": "energy level",
                AFF_TRAIT_KEY: "affection",
                "Adaptability Level": "living situation",
                "Good With Young Children": "family needs",
                "Trainability Level": "training needs",
                "Shedding Level": "shedding level",
            }
            context = context_map.get(trait, trait.lower().replace("_", " "))
            if delta <= 1:
                explanations.append(f"It's a great match for your **{context}**, being **{desc}**.")
            else:
                explanations.append(f"It's a good match for your **{context}**, being **{desc}**.")
            explained_traits.add(trait)

    if not explanations and AFF_TRAIT_KEY in available_traits:
        val = int(breed_row[AFF_TRAIT_KEY])
        desc = get_desc(AFF_TRAIT_KEY, val)
        explanations.append(f"This breed is known for being **{desc}** with its family.")

    return "\n".join([f"- {e}" for e in explanations])


# -------------------------
# Streamlit UI & chat flow
# -------------------------
st.set_page_config(page_title="DoggoMatch", page_icon="🐾", layout="centered")

if os.path.exists(BG_IMAGE_PATH):
    apply_custom_theme(BG_IMAGE_PATH)
else:
    st.warning(f"Background image file not found at: {BG_IMAGE_PATH}")

st.sidebar.image("images/dog_logo.png", width=150)
st.sidebar.title("🐾 DoggoMatch")
st.sidebar.info("I’m DoggoMatch! Tell me about your lifestyle and I’ll suggest the top 3 dog breeds for you.")

st.title("Find Your Perfect Dog Companion!")

if "step" not in st.session_state:
    st.session_state.step = 0
    st.session_state.responses = {}

questions = [
    (f"💖 {AFF_TRAIT_KEY}: On a scale of 1-5, how affectionate do you want your dog to be with family?", AFF_TRAIT_KEY),
    ("⚡ Energy Level: On a scale of 1–5, how active are you daily? (1=calm, 5=very active)", "Energy Level"),
    ("👶 Good With Young Children: Do you have young children? (yes/no)", "Good With Young Children"),
    ("🐕 Good With Other Dogs: Do you have other pets or dogs? (yes/no)", "Good With Other Dogs"),
    ("🏠 Adaptability Level: What type of home do you live in? (apartment/house/large house)", "Adaptability Level"),
    ("💇 Shedding Level: Do you prefer a low-maintenance dog with minimal shedding? (yes/no)", "Shedding Level"),
    ("🎓 Trainability Level: On a scale of 1–5, how much time can you spend training your dog?", "Trainability Level"),
    ("💬 Anything else you'd like to mention? (e.g., 'tiny, furry, quiet, must be protective')", "Additional Notes") # Updated example
]

st.progress(min(100, int((st.session_state.step / len(questions)) * 100)))

if st.session_state.step < len(questions):
    q_text, q_key = questions[st.session_state.step]
    st.markdown(f"**{q_text}**")
    with st.form(key=f"form_{st.session_state.step}"):
        user_input = st.text_input("Your answer:", key=f"input_{st.session_state.step}")
        submitted = st.form_submit_button("Submit")

    components.html(
        """
        <script>
            function setFocus() {
                try {
                    var inputs = window.parent.document.querySelectorAll("input[type=text]");
                    if (inputs.length > 0) {
                        inputs[inputs.length - 1].focus();
                    }
                } catch(e) {}
            }
            setTimeout(setFocus, 100);
        </script>
        """,
        height=0,
    )

    if submitted:
        if not user_input.strip() and q_key != "Additional Notes":
            st.warning("Please enter an answer so I can help 🐶")
        else:
            st.session_state.responses[q_key] = user_input.strip()
            st.session_state.step += 1
            st.rerun()
else:
    st.success("Thanks — I’ve collected your answers. Computing best matches... 🐾")

    r = st.session_state.responses
    prefs = {}

    # Parse main questions into base prefs
    aff_ans = r.get(AFF_TRAIT_KEY, "3")
    try:
        prefs[AFF_TRAIT_KEY] = max(1, min(5, int(aff_ans)))
    except:
        prefs[AFF_TRAIT_KEY] = 5 if "high" in aff_ans.lower() else (2 if "low" in aff_ans.lower() else 4)

    e_ans = r.get("Energy Level", "3")
    try:
        prefs["Energy Level"] = max(1, min(5, int(e_ans)))
    except:
        prefs["Energy Level"] = 5 if is_similar(e_ans, "high") or "active" in e_ans.lower() else (2 if is_similar(e_ans, "low") or "calm" in e_ans.lower() else 3)

    gwc = interpret_yes_no_answer(r.get("Good With Young Children", "no"))
    prefs["Good With Young Children"] = 5 if gwc is True else 3

    gwd = interpret_yes_no_answer(r.get("Good With Other Dogs", "no"))
    prefs["Good With Other Dogs"] = 5 if gwd is True else 3

    home_cat = interpret_home_answer(r.get("Adaptability Level", "house"))
    if home_cat == "apartment":
        prefs["Adaptability Level"] = 5
    elif home_cat == "large":
        prefs["Adaptability Level"] = 2
    else:
        prefs["Adaptability Level"] = 4

    shed = interpret_yes_no_answer(r.get("Shedding Level", "no"))
    prefs["Shedding Level"] = 1 if shed is True else 5

    tr_ans = r.get("Trainability Level", "3")
    try:
        prefs["Trainability Level"] = max(1, min(5, int(tr_ans)))
    except:
        prefs["Trainability Level"] = 5 if "lot" in tr_ans.lower() or is_similar(tr_ans, "high") else 3

    # Additional Notes
    notes = r.get("Additional Notes", "")
    # Trait columns - must match CSV
    trait_columns = [
        AFF_TRAIT_KEY, 'Good With Young Children', 'Good With Other Dogs',
        'Shedding Level', 'Coat Grooming Frequency', 'Drooling Level',
        'Openness To Strangers', 'Playfulness Level', 'Watchdog/Protective Nature',
        'Adaptability Level', 'Trainability Level', 'Energy Level',
        'Barking Level', 'Mental Stimulation Needs'
    ]

    available_trait_columns = [col for col in trait_columns if col in breed_data.columns]

    if not available_trait_columns:
        st.error(f"Critical Error: None of the required traits {trait_columns} were found in your 'clean_breed_traits.csv'. Please check your column names.")
        st.stop()
    elif len(available_trait_columns) < 5:
        st.warning(f"Warning: Only found {len(available_trait_columns)} matching traits. Results may be limited.")
        st.warning(f"Found: {available_trait_columns}")

    # Merge notes with base prefs using weighted merging
    final_prefs = {}
    for t in available_trait_columns:
        final_prefs[t] = prefs.get(t, 3)

    if notes and notes.strip().lower() not in ("none", "no", "n"):
        # ** THIS IS THE KEY STEP **
        # This function now gives much more weight to the notes.
        final_prefs = adjust_preferences_from_notes_weighted(notes, final_prefs, available_trait_columns)

    # Filter to breeds that have images in your dataset (so recommendations are inside dataset)
    breeds_with_images = []
    if os.path.exists(IMAGE_DATASET_DIR):
        for folder_name in os.listdir(IMAGE_DATASET_DIR):
            folder_path = os.path.join(IMAGE_DATASET_DIR, folder_name)
            if os.path.isdir(folder_path):
                if any(f.lower().endswith(('.jpg', '.jpeg', '.png')) for f in os.listdir(folder_path)):
                    for breed_csv_name in breed_data['Breed']:
                        if is_similar(folder_name.replace("_", " "), breed_csv_name, thresh=80):
                            breeds_with_images.append(breed_csv_name)
                            break

    filtered_breed_data = breed_data[breed_data['Breed'].isin(breeds_with_images)].copy()
    if filtered_breed_data.empty:
        st.error("No compatible breeds found between your CSV data and your image dataset. Check your folder names!")
        st.stop()

    breed_matrix = filtered_breed_data[available_trait_columns].astype(float).to_numpy()
    user_vector_data = [final_prefs[t] for t in available_trait_columns]
    user_vector = np.array(user_vector_data).reshape(1, -1)
    sims = cosine_similarity(user_vector, breed_matrix)[0]
    filtered_breed_data["Similarity"] = sims
    top_matches = filtered_breed_data.sort_values(by="Similarity", ascending=False).head(3).reset_index(drop=True)

    st.markdown("### 📝 Quick summary of your preferences")
    st.info(preference_summary_text(final_prefs))

    st.header("🐾 Top 3 Matches")
    for idx, row in top_matches.iterrows():
        breed_name = row["Breed"]
        sim = row["Similarity"]
        match_score = sim * 100
        st.subheader(f"{idx+1}. {breed_name} — Match Score: {match_score:.1f}%")
        img = get_closest_image_for_breed(breed_name)
        if img:
            st.image(img, width=350, caption=breed_name)
        else:
            st.error(f"📸 Failed to locate image for '{breed_name}'.")

        md = generate_breed_explanation(row, final_prefs, notes, available_trait_columns)
        st.markdown("**✨ Why this breed fits you:**")
        st.markdown(md)
        st.divider()

    st.markdown("### 🐶 Final thought")
    st.write(f"**{preference_summary_text(final_prefs)}**")

    if st.button("🔁 Start over"):
        st.session_state.step = 0
        st.session_state.responses = {}
        st.rerun()