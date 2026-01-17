# fire_detector_final_professional.py - Interface professionnelle minimale et robuste
import streamlit as st
import folium
from streamlit_folium import st_folium
import requests
import ee
import numpy as np
from PIL import Image
import torch
from torchvision import models, transforms
import os
from datetime import datetime, timedelta, timezone

# ==============================
# Configuration de la page
# ==============================
st.set_page_config(
    page_title="Système de Détection d'Incendies",
    layout="wide"
)

# ==============================
# Initialisation Google Earth Engine
# ==============================
PROJECT_ID = "forest-fire-detection-484211"
try:
    # Essayer d'authentifier si nécessaire
    try:
        ee.Initialize(project=PROJECT_ID)
    except Exception:
        # Si l'initialisation échoue, essayer d'authentifier d'abord
        ee.Authenticate()
        ee.Initialize(project=PROJECT_ID)
except Exception as e:
    st.warning(f"⚠️ Google Earth Engine non disponible: {str(e)}")
    st.info("💡 L'application fonctionnera en mode dégradé (avec données simulées)")
    ee = None  # Désactiver EE si l'authentification échoue

# ==============================
# Chargement du modèle
# ==============================
@st.cache_resource
def load_model():
    model_path = "models/fire_classifier.pth"
    if not os.path.exists(model_path):
        st.error("Modèle introuvable. Veuillez exécuter train_classifier.py")
        st.stop()
    model = models.resnet18()
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    return model

model = load_model()

# ==============================
# Fonctions principales
# ==============================

def get_latest_wildfires(limit=10):
    url = "https://eonet.gsfc.nasa.gov/api/v3/events"  
    params = {"category": "wildfires", "status": "open", "limit": limit}
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        return response.json().get('events', [])
    except Exception:
        # Données simulées en cas d'échec
        return [
            {"title": "Prescribed Burn - Oklahoma", "geometry": [{"coordinates": [-96.6082, 34.5344]}]},
            {"title": "Wildfire - California", "geometry": [{"coordinates": [-117.0, 34.0]}]},
            {"title": "Controlled Fire - Greece", "geometry": [{"coordinates": [23.7275, 37.9838]}]},
        ]

def download_sentinel2_from_gee(lat, lon):
    # Vérifier si EE est disponible
    if ee is None:
        return None
    
    try:
        point = ee.Geometry.Point([lon, lat])
        region = point.buffer(5000).bounds()
        today = datetime.now(timezone.utc)
        start_date = (today - timedelta(days=30)).strftime("%Y-%m-%d")
        end_date = today.strftime("%Y-%m-%d")
        
        s2 = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
              .filterBounds(point)
              .filterDate(start_date, end_date)
              .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 50))
              .sort('CLOUDY_PIXEL_PERCENTAGE')
              .first())
        
        if s2 is None:
            return None
        
        rgb = s2.select(['B4', 'B3', 'B2'])
        url = rgb.getThumbURL({
            'region': region.getInfo()['coordinates'],
            'dimensions': 512,
            'min': 0,
            'max': 3000,
            'format': 'jpg'
        })
        
        response = requests.get(url, timeout=15)
        if response.status_code != 200:
            return None
        
        from io import BytesIO
        img = Image.open(BytesIO(response.content))
        return np.array(img).astype(np.float32) / 255.0
    except Exception:
        return None

def predict_fire(rgb_image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img_pil = Image.fromarray((rgb_image * 255).astype(np.uint8))
    tensor = transform(img_pil).unsqueeze(0)
    with torch.no_grad():
        output = model(tensor)
        prob = torch.softmax(output, dim=1)[0]
        is_fire = prob[1] > 0.5
        confidence = prob[1].item()
    return is_fire, confidence

# ==============================
# Interface principale
# ==============================

st.title("Système de Détection d'Incendies de Forêt")

# Bouton principal
if st.button("Rechercher les incendies récents"):
    events = get_latest_wildfires(limit=10)
    st.session_state.events = events

# Affichage des résultats
if hasattr(st.session_state, 'events') and st.session_state.events:
    events = st.session_state.events
    
    # Carte interactive
    m = folium.Map(location=[20, 0], zoom_start=2)
    for event in events:
        coords = event['geometry'][0]['coordinates']
        lon, lat = coords[0], coords[1]
        folium.Marker(
            location=[lat, lon],
            popup=event['title'],
            icon=folium.Icon(color='red')
        ).add_to(m)
    
    st.subheader("Carte mondiale des incendies")
    st_folium(m, width=700, height=400)
    
    # Analyse détaillée
    st.subheader(f"Détails des {len(events)} incendies trouvés")
    
    for i, event in enumerate(events):
        title = event['title']
        coords = event['geometry'][0]['coordinates']
        lon, lat = coords[0], coords[1]
        
        with st.expander(f"{title} ({lat:.4f}, {lon:.4f})"):
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.write(f"Coordonnées: {lat:.4f}, {lon:.4f}")
            
            if st.button("Analyser", key=f"btn_{i}"):
                with st.spinner("Téléchargement de l'image satellite..."):
                    rgb_image = download_sentinel2_from_gee(lat, lon)
                
                if rgb_image is not None:
                    with col1:
                       st.image(rgb_image, caption="Image Sentinel-2", width="content")
                    with st.spinner("Analyse par intelligence artificielle..."):
                        is_fire, conf = predict_fire(rgb_image)
                    with col2:
                        if is_fire:
                            st.error(f"FEU DETECTE\nConfiance : {conf:.2%}")
                        else:
                            st.success(f"PAS DE FEU\nConfiance : {1-conf:.2%}")
                else:
                    with col2:
                        st.warning("Aucune image satellite disponible.")

# Analyse manuelle
st.markdown("---")
st.subheader("Analyse manuelle d'une zone")
col1, col2 = st.columns(2)
lat_input = col1.number_input("Latitude", value=34.5344, format="%.4f")
lon_input = col2.number_input("Longitude", value=-96.6082, format="%.4f")

if st.button("Analyser cette zone"):
    with st.spinner("Traitement en cours..."):
        rgb_image = download_sentinel2_from_gee(lat_input, lon_input)
        if rgb_image is not None:
            st.image(rgb_image, width=400)
            is_fire, conf = predict_fire(rgb_image)
            if is_fire:
                st.error(f"FEU DETECTE - Confiance : {conf:.2%}")
            else:
                st.success(f"PAS DE FEU - Confiance : {1-conf:.2%}")
        else:
            st.warning("Aucune image satellite disponible pour cette zone.")

# Pied de page
st.markdown("---")
st.caption("Projet d'Intelligence Artificielle – Données : NASA EONET & Copernicus Sentinel-2")