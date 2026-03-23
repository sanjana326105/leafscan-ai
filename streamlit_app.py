import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import json

st.set_page_config(page_title="LeafScan AI", page_icon="🌿", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,700;0,9..144,800;1,9..144,700&display=swap');

:root {
    --bg:       #f4f6f0;
    --white:    #ffffff;
    --card:     #ffffff;
    --border:   #dde5d6;
    --border2:  #c8d4be;
    --ink:      #141c12;
    --ink2:     #3a5035;
    --ink3:     #7a9272;
    --green:    #2e7d4f;
    --green-l:  #e8f5ee;
    --green-m:  #b0d4be;
    --green-d:  #1a5c38;
    --amber:    #c07a10;
    --amber-l:  #fef4e4;
    --red:      #bf3040;
    --red-l:    #fef0f2;
    --sh1:      0 1px 4px rgba(20,28,18,0.06);
    --sh2:      0 4px 24px rgba(20,28,18,0.09);
    --sh3:      0 8px 48px rgba(20,28,18,0.12);
    --radius:   16px;
}

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, .stApp, [class*="css"] {
    font-family: 'Outfit', sans-serif !important;
    background: var(--bg) !important;
    color: var(--ink) !important;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding: 0 !important;
    max-width: 700px !important;
    margin: 0 auto !important;
}

.ls-nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 1.4rem 0 0.6rem;
}
.ls-nav-brand { display: flex; align-items: center; gap: 10px; }
.ls-nav-icon {
    width: 36px; height: 36px;
    background: var(--ink);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem; flex-shrink: 0;
}
.ls-nav-name {
    font-family: 'Fraunces', serif;
    font-size: 1.25rem; font-weight: 800;
    color: var(--ink); letter-spacing: -0.3px;
}
.ls-nav-name span { color: var(--green); }
.ls-nav-right {
    display: flex; align-items: center; gap: 6px;
    background: var(--green-l); border: 1px solid var(--green-m);
    border-radius: 20px; padding: 0.3rem 0.85rem;
}
.ls-live-dot {
    width: 6px; height: 6px; background: var(--green);
    border-radius: 50%; animation: livepulse 2s ease-in-out infinite;
}
@keyframes livepulse {
    0%,100% { opacity:1; transform:scale(1); }
    50%      { opacity:0.5; transform:scale(0.85); }
}
.ls-live-txt { font-size: 0.67rem; font-weight: 700; color: var(--green); letter-spacing: 0.3px; }

.ls-hero {
    background: var(--ink); border-radius: var(--radius);
    padding: 2.4rem 2.6rem 2.2rem; margin: 0.8rem 0 1rem;
    position: relative; overflow: hidden;
}
.ls-hero-bg1 {
    position: absolute; right: -60px; top: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(46,125,79,0.2) 0%, transparent 70%);
    border-radius: 50%; pointer-events: none;
}
.ls-hero-bg2 {
    position: absolute; left: -40px; bottom: -40px;
    width: 180px; height: 180px;
    background: radial-gradient(circle, rgba(46,125,79,0.12) 0%, transparent 70%);
    border-radius: 50%; pointer-events: none;
}
.ls-hero-tag {
    display: inline-flex; align-items: center; gap: 7px;
    font-size: 0.6rem; font-weight: 700; letter-spacing: 2.5px;
    text-transform: uppercase; color: #5ab87a; margin-bottom: 0.9rem;
}
.ls-hero-tag-line { width: 24px; height: 1.5px; background: #5ab87a; border-radius: 2px; }
.ls-hero-h {
    font-family: 'Fraunces', serif; font-size: 3rem; font-weight: 800;
    color: #ffffff; line-height: 1.05; letter-spacing: -1.5px; margin-bottom: 1rem;
}
.ls-hero-h em { font-style: italic; color: #6dcc8a; }
.ls-hero-p { font-size: 0.82rem; color: #607860; line-height: 1.75; max-width: 400px; font-weight: 300; }
.ls-hero-acc {
    display: inline-flex; align-items: center; gap: 8px; margin-top: 1.4rem;
    background: rgba(46,125,79,0.15); border: 1px solid rgba(46,125,79,0.3);
    border-radius: 8px; padding: 0.5rem 1rem;
}
.ls-acc-num { font-family: 'Fraunces', serif; font-size: 1.2rem; font-weight: 800; color: #6dcc8a; line-height: 1; }
.ls-acc-lbl { font-size: 0.68rem; color: #507050; font-weight: 400; line-height: 1.3; }

.ls-form {
    background: var(--card); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 2rem 2.2rem;
    margin: 0.8rem 0; box-shadow: var(--sh1);
}
.ls-lbl { font-size: 0.62rem; font-weight: 700; letter-spacing: 2px; text-transform: uppercase; color: var(--ink2); display: block; margin-bottom: 0.25rem; }
.ls-hint { font-size: 0.73rem; color: var(--ink3); margin-bottom: 0.7rem; line-height: 1.5; }
.ls-sep { border: none; border-top: 1px solid var(--border); margin: 1.4rem 0; }

.ls-result {
    background: var(--card); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 1.8rem 2rem;
    margin: 1rem 0 0.6rem; box-shadow: var(--sh2);
}
.ls-result.ok   { border-left: 4px solid var(--green); }
.ls-result.warn { border-left: 4px solid var(--amber); background: #fefdf9; }
.ls-result.bad  { border-left: 4px solid var(--red);   background: #fefafb; }
.ls-r-flex { display: flex; align-items: flex-start; justify-content: space-between; gap: 1rem; margin-bottom: 1rem; }
.ls-r-eyebrow { font-size: 0.57rem; font-weight: 700; letter-spacing: 2.5px; text-transform: uppercase; color: var(--ink3); margin-bottom: 0.3rem; }
.ls-r-name { font-family: 'Fraunces', serif; font-size: 1.7rem; font-weight: 800; color: var(--ink); line-height: 1.1; letter-spacing: -0.5px; }
.ls-conf-box { flex-shrink: 0; background: var(--bg); border: 1px solid var(--border); border-radius: 10px; padding: 0.65rem 1rem; text-align: center; min-width: 65px; }
.ls-conf-num { font-family: 'Fraunces', serif; font-size: 1.25rem; font-weight: 800; color: var(--ink); line-height: 1; }
.ls-conf-lbl { font-size: 0.5rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; color: var(--ink3); margin-top: 2px; }
.ls-tags { display: flex; flex-wrap: wrap; gap: 0.4rem; }
.ls-tag { font-size: 0.65rem; font-weight: 700; padding: 0.26rem 0.72rem; border-radius: 6px; letter-spacing: 0.2px; }
.lt-g { background: var(--green-l); color: var(--green-d); border: 1px solid var(--green-m); }
.lt-a { background: var(--amber-l); color: var(--amber);   border: 1px solid #f0c878; }
.lt-r { background: var(--red-l);   color: var(--red);     border: 1px solid #e8b0b8; }
.lt-n { background: #f0f4ec; color: #4a5e48; border: 1px solid #d0dcc8; }

.ls-rec {
    background: var(--card); border: 1px solid var(--border);
    border-radius: var(--radius); overflow: hidden; margin: 0.8rem 0;
    box-shadow: var(--sh1); transition: box-shadow 0.2s, transform 0.2s;
}
.ls-rec:hover { box-shadow: var(--sh2); transform: translateY(-2px); }
.ls-rec-hd { background: var(--bg); border-bottom: 1px solid var(--border); padding: 0.85rem 1.6rem; display: flex; align-items: center; gap: 10px; }
.ls-rec-bar { width: 3px; height: 18px; border-radius: 2px; flex-shrink: 0; }
.bar-r { background: #e05040; }
.bar-a { background: #e0a020; }
.bar-b { background: #4080e0; }
.ls-rec-ttl { font-size: 0.68rem; font-weight: 800; letter-spacing: 1.8px; text-transform: uppercase; color: var(--ink); }
.ls-rec-bd { padding: 1rem 1.6rem; }
.ls-ri { display: flex; align-items: flex-start; gap: 10px; padding: 0.55rem 0; border-bottom: 1px solid #f0f4ec; font-size: 0.83rem; color: var(--ink2); line-height: 1.65; }
.ls-ri:last-child { border-bottom: none; padding-bottom: 0; }
.ls-ri.crit { color: var(--red);   font-weight: 700; }
.ls-ri.imp  { color: var(--amber); font-weight: 700; }
.ls-rn { min-width: 20px; height: 20px; border-radius: 5px; font-size: 0.58rem; font-weight: 800; display: flex; align-items: center; justify-content: center; flex-shrink: 0; margin-top: 2px; }
.n-g { background: var(--green-l); color: var(--green-d); border: 1px solid var(--green-m); }
.n-r { background: var(--red-l);   color: var(--red);     border: 1px solid #e8b0b8; }
.n-a { background: var(--amber-l); color: var(--amber);   border: 1px solid #f0c878; }

.ls-tbl { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
.ls-tbl th { background: var(--bg); color: var(--ink2); font-size: 0.58rem; font-weight: 800; letter-spacing: 1.8px; text-transform: uppercase; padding: 0.6rem 1.2rem; text-align: left; border-bottom: 1px solid var(--border); }
.ls-tbl td { padding: 0.65rem 1.2rem; border-bottom: 1px solid #f0f4ec; color: var(--ink2); vertical-align: top; line-height: 1.45; }
.ls-tbl td:first-child { font-weight: 700; color: var(--ink); }
.ls-tbl tr:last-child td { border-bottom: none; }
.ls-tbl tr:hover td { background: #f8fbf6; }

[data-testid="stFileUploader"] > div { background: var(--bg) !important; border: 1.5px dashed var(--border2) !important; border-radius: 10px !important; transition: all 0.2s !important; }
[data-testid="stFileUploader"] > div:hover { border-color: var(--green) !important; background: var(--green-l) !important; }
[data-testid="stSelectbox"] > div > div { background: var(--bg) !important; border: 1.5px solid var(--border2) !important; border-radius: 9px !important; font-family: 'Outfit', sans-serif !important; font-size: 0.86rem !important; font-weight: 500 !important; color: var(--ink) !important; }
.stButton > button { background: var(--ink) !important; color: #ffffff !important; border: none !important; border-radius: 10px !important; font-family: 'Outfit', sans-serif !important; font-weight: 700 !important; font-size: 0.88rem !important; letter-spacing: 0.5px !important; padding: 0.78rem 2rem !important; box-shadow: 0 3px 14px rgba(20,28,18,0.22) !important; transition: all 0.2s !important; }
.stButton > button:hover { background: var(--green) !important; box-shadow: 0 5px 22px rgba(46,125,79,0.32) !important; transform: translateY(-1px) !important; }
[data-testid="stImage"] img { border-radius: 12px !important; border: 1px solid var(--border) !important; box-shadow: var(--sh1) !important; }
.stAlert { border-radius: 10px !important; font-family: 'Outfit', sans-serif !important; font-size: 0.82rem !important; font-weight: 500 !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model/crop_disease_model.h5")

@st.cache_data
def load_class_indices():
    with open("model/class_indices.json", "r") as f:
        ci = json.load(f)
    return {v: k for k, v in ci.items()}

model          = load_model()
index_to_class = load_class_indices()
IMG_H, IMG_W   = 224, 224
SEVERITY_MAP   = {"Seedling": "High", "Vegetative": "Medium", "Flowering": "Medium", "Fruiting": "Low"}

DISEASE_DB = {
    "tomato___early_blight": {
        "immediate": ["Remove all leaves showing brown spots and discard far away from the field.", "Spray Mancozeb 75% WP at 2.5g per litre on the whole plant today."],
        "preventive": ["Always water at the base of the plant — never wet the leaves.", "Apply a preventive fungicide spray every 10 days during rainy season."],
        "pesticides": [{"name": "Mancozeb 75% WP", "dose": "2.5 g/litre", "frequency": "Every 7 days", "note": "Spray both sides of leaves"}, {"name": "Chlorothalonil 75% WP", "dose": "2 g/litre", "frequency": "Every 7–10 days", "note": "Apply before rain"}]
    },
    "tomato___late_blight": {
        "immediate": ["Remove and destroy all infected leaves and stems — do not leave on the ground.", "Apply Metalaxyl + Mancozeb 72% WP at 2g per litre within 24 hours."],
        "preventive": ["Do not plant tomatoes in the same soil two seasons in a row.", "Spray preventive fungicide every 7 days in cool and humid weather."],
        "pesticides": [{"name": "Metalaxyl + Mancozeb 72% WP", "dose": "2 g/litre", "frequency": "Every 7 days", "note": "Best for late blight"}, {"name": "Copper Oxychloride 50% WP", "dose": "3 g/litre", "frequency": "Every 10 days", "note": "Good for early-stage infection"}]
    },
    "tomato___leaf_mold": {
        "immediate": ["Remove all affected leaves and increase airflow by pruning dense growth.", "Spray Chlorothalonil 75% WP at 2g per litre immediately."],
        "preventive": ["Water only at the base — overhead watering makes leaf mold worse.", "Keep spacing between plants wide for good air circulation."],
        "pesticides": [{"name": "Chlorothalonil 75% WP", "dose": "2 g/litre", "frequency": "Every 10 days", "note": "Effective against leaf mold"}, {"name": "Mancozeb 75% WP", "dose": "2.5 g/litre", "frequency": "Every 7 days", "note": "Use as protective spray"}]
    },
    "tomato___septoria_leaf_spot": {
        "immediate": ["Pick off all spotted leaves from the bottom of the plant and discard them.", "Spray Carbendazim 50% WP at 1g per litre across the whole plant immediately."],
        "preventive": ["Mulch around the base of plants to stop soil from splashing onto leaves.", "Rotate tomatoes with non-related crops every growing season."],
        "pesticides": [{"name": "Carbendazim 50% WP", "dose": "1 g/litre", "frequency": "Every 10 days", "note": "Systemic — works from inside"}, {"name": "Mancozeb 75% WP", "dose": "2.5 g/litre", "frequency": "Every 7 days", "note": "Apply before rain"}]
    },
    "tomato___bacterial_spot": {
        "immediate": ["Stop all overhead irrigation — switch to drip watering at the base immediately.", "Spray Copper Oxychloride 50% WP at 3g per litre on all plants today."],
        "preventive": ["Disinfect all farm tools with alcohol before and after each use.", "Use only certified disease-free tomato seeds or seedlings every season."],
        "pesticides": [{"name": "Copper Oxychloride 50% WP", "dose": "3 g/litre", "frequency": "Every 7–10 days", "note": "Best for bacterial spot"}, {"name": "Copper Hydroxide 77% WP", "dose": "2.5 g/litre", "frequency": "Every 10 days", "note": "Apply before wet weather"}]
    },
    "tomato___tomato_mosaic_virus": {
        "immediate": ["Remove and destroy every infected plant immediately — do not touch healthy plants after.", "Wash hands with soap and disinfect all tools that touched infected plants."],
        "preventive": ["Use only certified virus-free tomato seeds every season.", "Control aphids weekly using Imidacloprid — aphids carry and spread this virus."],
        "pesticides": [{"name": "Imidacloprid 17.8% SL", "dose": "0.5 ml/litre", "frequency": "Every 10 days", "note": "Controls aphids that spread virus"}, {"name": "Neem Oil 1500 ppm", "dose": "5 ml/litre", "frequency": "Every 7 days", "note": "Organic — safe near harvest"}]
    },
    "tomato___spider_mites two-spotted_spider_mite": {
        "immediate": ["Spray undersides of all leaves with clean water to wash off the mites.", "Apply Abamectin 1.8% EC at 0.5ml per litre on all affected plants today."],
        "preventive": ["Keep plants well watered — dry stressed plants attract spider mites.", "Spray neem oil every 7 days during hot and dry weather as prevention."],
        "pesticides": [{"name": "Abamectin 1.8% EC", "dose": "0.5 ml/litre", "frequency": "Every 7 days", "note": "Spray directly on leaf undersides"}, {"name": "Neem Oil 1500 ppm", "dose": "5 ml/litre", "frequency": "Every 7 days", "note": "Organic — works as prevention too"}]
    },
    "potato___early_blight": {
        "immediate": ["Remove all leaves with dark brown target-shaped spots and dispose away from field.", "Spray Mancozeb 75% WP at 2.5g per litre on the whole crop immediately."],
        "preventive": ["Do not plant potatoes in the same field two seasons in a row.", "Apply preventive fungicide every 10 days from mid-season onwards."],
        "pesticides": [{"name": "Mancozeb 75% WP", "dose": "2.5 g/litre", "frequency": "Every 7–10 days", "note": "Apply before and after rain"}, {"name": "Chlorothalonil 75% WP", "dose": "2 g/litre", "frequency": "Every 7 days", "note": "Broad spectrum protection"}]
    },
    "potato___late_blight": {
        "immediate": ["Remove and burn all infected potato plants immediately — do not compost.", "Apply Metalaxyl + Mancozeb 72% WP at 2g per litre across the entire field today."],
        "preventive": ["Plant only certified blight-resistant potato varieties.", "Spray preventive fungicide every 7 days in cool and rainy weather."],
        "pesticides": [{"name": "Metalaxyl + Mancozeb 72% WP", "dose": "2 g/litre", "frequency": "Every 7 days", "note": "Best for potato late blight"}, {"name": "Fosetyl-Aluminium 80% WP", "dose": "2.5 g/litre", "frequency": "Every 14 days", "note": "Absorbed into plant tissue"}]
    },
    "apple___apple_scab": {
        "immediate": ["Collect and burn all fallen leaves under the apple trees right away.", "Spray Captan 50% WP at 2.5g per litre on all trees today."],
        "preventive": ["Rake and burn all leaf litter from the ground at end of every season.", "Start preventive fungicide sprays from bud burst stage every spring."],
        "pesticides": [{"name": "Captan 50% WP", "dose": "2.5 g/litre", "frequency": "Every 7–10 days", "note": "Apply before and after rain"}, {"name": "Myclobutanil 10% WP", "dose": "1 g/litre", "frequency": "Every 14 days", "note": "Stops established infections"}]
    },
    "apple___black_rot": {
        "immediate": ["Remove all mummified fruit and dead wood from the apple tree immediately.", "Spray Captan 50% WP at 2.5g per litre on all affected trees today."],
        "preventive": ["Prune and remove all dead or diseased wood from the tree every season.", "Collect and destroy all fallen and mummified fruit from the ground promptly."],
        "pesticides": [{"name": "Captan 50% WP", "dose": "2.5 g/litre", "frequency": "Every 10 days", "note": "Most effective for black rot"}, {"name": "Thiophanate-methyl 70% WP", "dose": "1.5 g/litre", "frequency": "Every 14 days", "note": "Systemic fungicide"}]
    },
    "apple___cedar_apple_rust": {
        "immediate": ["Remove and dispose of all heavily infected leaves from the apple tree.", "Spray Myclobutanil 10% WP at 1g per litre — begin from early spring."],
        "preventive": ["Plant only rust-resistant apple varieties in your orchard.", "Remove nearby cedar or juniper trees if possible — they spread this disease."],
        "pesticides": [{"name": "Myclobutanil 10% WP", "dose": "1 g/litre", "frequency": "Every 7–10 days in spring", "note": "Apply from pink bud to petal fall"}, {"name": "Trifloxystrobin 25% WG", "dose": "0.5 g/litre", "frequency": "Every 14 days", "note": "Long-lasting protective action"}]
    },
    "corn_(maize)___common_rust_": {
        "immediate": ["Apply Propiconazole 25% EC at 1ml per litre across the entire maize field immediately.", "Scout the field every 3 days to track how quickly the rust is spreading."],
        "preventive": ["Plant rust-resistant maize hybrid varieties every season.", "Apply preventive fungicide at tasselling stage — highest rust risk period."],
        "pesticides": [{"name": "Propiconazole 25% EC", "dose": "1 ml/litre", "frequency": "Every 14 days", "note": "Best systemic for corn rust"}, {"name": "Tebuconazole 25.9% EC", "dose": "1 ml/litre", "frequency": "Every 14 days", "note": "Broad-spectrum corn fungicide"}]
    },
    "corn_(maize)___northern_leaf_blight": {
        "immediate": ["Apply Azoxystrobin 23% SC at 1ml per litre across the maize field as soon as possible.", "Monitor plants every 3 to 5 days to track how fast the lesions are spreading."],
        "preventive": ["Plant only blight-resistant maize varieties each growing season.", "Rotate maize with soybean or other non-maize crops every season."],
        "pesticides": [{"name": "Azoxystrobin 23% SC", "dose": "1 ml/litre", "frequency": "Every 14 days", "note": "Best systemic and protective for corn"}, {"name": "Propiconazole 25% EC", "dose": "1 ml/litre", "frequency": "Every 14 days", "note": "Good systemic option"}]
    },
    "grape___black_rot": {
        "immediate": ["Remove all mummified berries and infected leaves from the grapevine immediately.", "Spray Myclobutanil 10% WP at 1g per litre on the entire vine today."],
        "preventive": ["Clear all mummified fruit and plant debris from the vineyard every season.", "Apply preventive fungicide from bud break through berry development stage."],
        "pesticides": [{"name": "Myclobutanil 10% WP", "dose": "1 g/litre", "frequency": "Every 10 days", "note": "Most effective for grape black rot"}, {"name": "Captan 50% WP", "dose": "2.5 g/litre", "frequency": "Every 7–10 days", "note": "Good protective option"}]
    },
    "grape___leaf_blight_(isariopsis_leaf_spot)": {
        "immediate": ["Remove all infected leaves from the vine and pick up fallen ones from the ground.", "Spray Mancozeb 75% WP at 2.5g per litre on the entire vine canopy today."],
        "preventive": ["Prune grapevines regularly to improve air circulation through the canopy.", "Apply protective fungicide spray every 10 days during the growing season."],
        "pesticides": [{"name": "Mancozeb 75% WP", "dose": "2.5 g/litre", "frequency": "Every 7–10 days", "note": "Broad-spectrum protective fungicide"}, {"name": "Copper Oxychloride 50% WP", "dose": "3 g/litre", "frequency": "Every 10 days", "note": "Effective for fungal and bacterial blight"}]
    },
    "pepper,_bell___bacterial_spot": {
        "immediate": ["Remove and discard all leaves and fruit with dark water-soaked spots immediately.", "Spray Copper Oxychloride 50% WP at 3g per litre on all pepper plants today."],
        "preventive": ["Use only certified disease-free pepper transplants every season.", "Never use overhead irrigation on pepper plants — always water at the base."],
        "pesticides": [{"name": "Copper Oxychloride 50% WP", "dose": "3 g/litre", "frequency": "Every 7 days", "note": "Best for pepper bacterial spot"}, {"name": "Copper Hydroxide 77% WP", "dose": "2.5 g/litre", "frequency": "Every 10 days", "note": "Apply before wet weather"}]
    },
    "strawberry___leaf_scorch": {
        "immediate": ["Remove and destroy all leaves showing dark purple burn-like spots immediately.", "Spray Captan 50% WP at 2.5g per litre on all strawberry plants right away."],
        "preventive": ["Plant strawberries in well-drained soil with enough spacing for good airflow.", "Replace old strawberry beds every 3 years to stop disease buildup in soil."],
        "pesticides": [{"name": "Captan 50% WP", "dose": "2.5 g/litre", "frequency": "Every 10 days", "note": "Effective for strawberry leaf diseases"}, {"name": "Myclobutanil 10% WP", "dose": "1 g/litre", "frequency": "Every 14 days", "note": "Systemic protection"}]
    },
    "peach___bacterial_spot": {
        "immediate": ["Remove and discard all spotted leaves and infected fruit from the tree immediately.", "Spray Copper Oxychloride 50% WP at 3g per litre on the whole tree today."],
        "preventive": ["Plant bacterial spot-resistant peach varieties in your orchard.", "Apply copper-based spray every 10 days during wet and rainy weather."],
        "pesticides": [{"name": "Copper Oxychloride 50% WP", "dose": "3 g/litre", "frequency": "Every 10 days", "note": "Standard treatment for peach"}, {"name": "Oxytetracycline 3.4% SP", "dose": "1.5 g/litre", "frequency": "Every 14 days", "note": "Antibiotic spray — very effective"}]
    },
    "cherry_(including_sour)___powdery_mildew": {
        "immediate": ["Remove and destroy all leaves with white powdery coating from the cherry tree.", "Spray Sulfur 80% WDG at 3g per litre on all branches and leaves immediately."],
        "preventive": ["Prune the cherry tree to open the canopy for better airflow and sunlight.", "Apply sulfur-based spray every 10 days from early spring as prevention."],
        "pesticides": [{"name": "Sulfur 80% WDG", "dose": "3 g/litre", "frequency": "Every 7 days", "note": "Do not spray above 32°C"}, {"name": "Myclobutanil 10% WP", "dose": "1 g/litre", "frequency": "Every 14 days", "note": "Stops established mildew"}]
    },
    "squash___powdery_mildew": {
        "immediate": ["Remove the most infected squash leaves immediately to reduce spore count.", "Spray Potassium Bicarbonate at 5g per litre or Sulfur 80% WDG at 3g per litre today."],
        "preventive": ["Plant squash in full sun — shaded plants are the worst affected.", "Apply neem oil spray every 10 days from the start of the growing season."],
        "pesticides": [{"name": "Potassium Bicarbonate 85% WP", "dose": "5 g/litre", "frequency": "Every 7 days", "note": "Organic — safe right up to harvest"}, {"name": "Sulfur 80% WDG", "dose": "3 g/litre", "frequency": "Every 7 days", "note": "Do not apply above 32°C"}]
    },
}


def get_recommendations(disease_label, severity, growth_stage):
    label = disease_label.lower().strip()
    if "healthy" in label:
        return {
            "immediate": ["Your crop appears healthy. Maintain current irrigation and fertilization schedule.", "Inspect all leaves every 7 days to catch any early signs of disease."],
            "preventive": ["Apply a preventive copper-based spray at the start of the rainy season.", "Rotate crops every season to stop soil-borne diseases from building up."],
            "pesticides": []
        }
    rec = DISEASE_DB.get(label)
    if rec is None:
        for key, data in DISEASE_DB.items():
            keywords = [w for w in key.replace("___", " ").replace("_", " ").split() if len(w) > 3]
            if any(word in label for word in keywords):
                rec = data
                break
    if rec is None:
        rec = {
            "immediate": ["Remove all visibly infected leaves and dispose away from the field.", "Spray Mancozeb 75% WP at 2.5g per litre across all plants as a protective measure."],
            "preventive": ["Rotate crops every season and use only certified disease-free seeds.", "Apply preventive fungicide every 14 days throughout the growing season."],
            "pesticides": [{"name": "Mancozeb 75% WP", "dose": "2.5 g/litre", "frequency": "Every 7 days", "note": "Broad-spectrum fungicide"}, {"name": "Copper Oxychloride 50% WP", "dose": "3 g/litre", "frequency": "Every 10 days", "note": "Covers bacterial and fungal diseases"}]
        }
    result = {"immediate": list(rec["immediate"]), "preventive": list(rec["preventive"]), "pesticides": list(rec["pesticides"])}
    if severity == "High":
        result["immediate"].insert(0, "CRITICAL — Seedling stage infection. Begin treatment within 12 hours to prevent total plant loss.")
    elif severity == "Medium":
        result["immediate"].insert(0, "IMPORTANT — Treat within 48 hours. This disease spreads quickly at this growth stage.")
    return result


def preprocess_image(uploaded_file):
    uploaded_file.seek(0)
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_W, IMG_H))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img


st.markdown("""
<div class="ls-nav">
    <div class="ls-nav-brand">
        <div class="ls-nav-icon">🌿</div>
        <div class="ls-nav-name">Leaf<span>Scan</span> AI</div>
    </div>
    <div class="ls-nav-right">
        <div class="ls-live-dot"></div>
        <span class="ls-live-txt">92% Accuracy</span>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="ls-hero">
    <div class="ls-hero-bg1"></div>
    <div class="ls-hero-bg2"></div>
    <div class="ls-hero-tag"><div class="ls-hero-tag-line"></div>AI-Powered Crop Disease Detection</div>
    <div class="ls-hero-h">Detect. Assess.<br><em>Protect.</em></div>
    <div class="ls-hero-p">Upload a leaf image and instantly get disease diagnosis, severity rating, and step-by-step treatment recommendations for your crop.</div>
    <div class="ls-hero-acc">
        <div class="ls-acc-num">92%</div>
        <div class="ls-acc-lbl">Model Accuracy</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="ls-form">', unsafe_allow_html=True)
st.markdown('<span class="ls-lbl">Upload Leaf Image</span>', unsafe_allow_html=True)
st.markdown('<div class="ls-hint">Use a clear, well-lit close-up photo — JPG, PNG or JPEG supported</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("", type=["jpg", "png", "jpeg"], label_visibility="collapsed")
st.markdown('<hr class="ls-sep">', unsafe_allow_html=True)
st.markdown('<span class="ls-lbl">Crop Growth Stage</span>', unsafe_allow_html=True)
st.markdown('<div class="ls-hint">Select the current growth stage for accurate severity assessment</div>', unsafe_allow_html=True)
growth_stage = st.selectbox("", options=["Seedling", "Vegetative", "Flowering", "Fruiting"], label_visibility="collapsed")
st.markdown('<hr class="ls-sep">', unsafe_allow_html=True)
analyze = st.button("Analyze Leaf Disease", use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

if uploaded_file is not None and analyze:
    col1, col2 = st.columns([1, 1.4])
    with col1:
        uploaded_file.seek(0)
        st.image(uploaded_file, caption="Uploaded Leaf", use_container_width=True)
    with col2:
        with st.spinner("Analyzing..."):
            img_array   = preprocess_image(uploaded_file)
            predictions = model.predict(img_array)
        confidence      = float(np.max(predictions))
        predicted_idx   = int(np.argmax(predictions))
        predicted_label = index_to_class[predicted_idx]
        display_name    = predicted_label.replace("___", " — ").replace("_", " ").title()
        is_healthy      = "healthy" in predicted_label.lower()
        severity        = "None" if is_healthy else SEVERITY_MAP.get(growth_stage, "Medium")
        if confidence >= 0.70:
            res_cls, conf_cls, conf_txt = "ls-result ok",   "lt-g", "Confirmed Detection"
        elif confidence >= 0.50:
            res_cls, conf_cls, conf_txt = "ls-result warn", "lt-a", "Low Confidence"
        else:
            res_cls, conf_cls, conf_txt = "ls-result bad",  "lt-r", "Very Low Confidence"
        sev_cls = {"High":"lt-r","Medium":"lt-a","Low":"lt-g","None":"lt-g"}[severity]
        st.markdown(f"""
        <div class="{res_cls}">
            <div class="ls-r-flex">
                <div>
                    <div class="ls-r-eyebrow">Detection Result</div>
                    <div class="ls-r-name">{display_name}</div>
                </div>
                <div class="ls-conf-box">
                    <div class="ls-conf-num">{confidence*100:.0f}%</div>
                    <div class="ls-conf-lbl">Confidence</div>
                </div>
            </div>
            <div class="ls-tags">
                <span class="ls-tag {conf_cls}">{conf_txt}</span>
                <span class="ls-tag {sev_cls}">Severity: {severity}</span>
                <span class="ls-tag lt-n">{growth_stage} Stage</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    rec = get_recommendations(predicted_label, severity, growth_stage)
    imm_html = ""
    for i, item in enumerate(rec["immediate"]):
        if "CRITICAL" in item:
            imm_html += f'<div class="ls-ri crit"><div class="ls-rn n-r">{i+1}</div><span>{item}</span></div>'
        elif "IMPORTANT" in item:
            imm_html += f'<div class="ls-ri imp"><div class="ls-rn n-a">{i+1}</div><span>{item}</span></div>'
        else:
            imm_html += f'<div class="ls-ri"><div class="ls-rn n-g">{i+1}</div><span>{item}</span></div>'
    st.markdown(f"""
    <div class="ls-rec">
        <div class="ls-rec-hd"><div class="ls-rec-bar bar-r"></div><span class="ls-rec-ttl">Immediate Actions</span></div>
        <div class="ls-rec-bd">{imm_html}</div>
    </div>
    """, unsafe_allow_html=True)

    prev_html = "".join([f'<div class="ls-ri"><div class="ls-rn n-g">{i+1}</div><span>{item}</span></div>' for i, item in enumerate(rec["preventive"])])
    st.markdown(f"""
    <div class="ls-rec">
        <div class="ls-rec-hd"><div class="ls-rec-bar bar-a"></div><span class="ls-rec-ttl">Preventive Measures</span></div>
        <div class="ls-rec-bd">{prev_html}</div>
    </div>
    """, unsafe_allow_html=True)

    if rec["pesticides"]:
        pest_rows = "".join([f"<tr><td>{p['name']}</td><td>{p['dose']}</td><td>{p['frequency']}</td><td>{p['note']}</td></tr>" for p in rec["pesticides"]])
        st.markdown(f"""
        <div class="ls-rec">
            <div class="ls-rec-hd"><div class="ls-rec-bar bar-b"></div><span class="ls-rec-ttl">Recommended Pesticides & Dosage</span></div>
            <div class="ls-rec-bd" style="padding:0">
                <table class="ls-tbl">
                    <thead><tr><th>Pesticide</th><th>Dosage</th><th>Frequency</th><th>Notes</th></tr></thead>
                    <tbody>{pest_rows}</tbody>
                </table>
            </div>
        </div>
        """, unsafe_allow_html=True)

elif uploaded_file is None and analyze:
    st.warning("Please upload a leaf image first.")
elif uploaded_file is not None and not analyze:
    st.info("Select a growth stage and click Analyze to get results.")