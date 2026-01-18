import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import pandas as pd
import time

# --- Gestion des dépendances ---
try:
    from ultralytics import YOLO
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
except ImportError:
    st.error("Modules manquants. Installez: pip install ultralytics sahi pandas")
    st.stop()

# --- Configuration de la page ---
st.set_page_config(page_title="Crowd Analytics Dashboard", page_icon="📊", layout="wide")

st.title("📊 Crowd Analytics Dashboard")
st.markdown("Monitoring et Analyse de foule en temps réel (Compatible ONNX/CPU)")

# --- 1. Gestion des Chemins et Modèles ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

PATH_DRONE = os.path.join(MODEL_DIR, "visdrone_best.onnx")
PATH_HUMAN = os.path.join(MODEL_DIR, "crowdhuman_best.onnx")

# --- 2. Barre Latérale (UPDATED) ---
st.sidebar.header("⚙️ Paramètres")

scenario = st.sidebar.radio("Scénario", ("🚁 Drone (Air)", "📹 Sol (Webcam/CCTV)"))

if scenario == "🚁 Drone (Air)":
    selected_model_path = PATH_DRONE
    model_name = "VisDrone (Petits objets)"
    use_sahi_default = True 
    conf_threshold = 0.3
    # UPDATE: Ajout de l'option Image
    source_type = st.sidebar.radio("Source", ["📁 Fichier Vidéo", "📷 Image"]) 
else:
    selected_model_path = PATH_HUMAN
    model_name = "CrowdHuman (Foule)"
    use_sahi_default = False 
    conf_threshold = 0.45
    # UPDATE: Ajout de l'option Image
    source_type = st.sidebar.radio("Source", ["🔴 Webcam Direct", "📁 Fichier Vidéo", "📷 Image"])

st.sidebar.info(f"🧠 Modèle : {model_name}")

# Seuil d'alerte pour la Data Visualization
THRESHOLD_ALERT = st.sidebar.slider("🚨 Seuil d'alerte (Personnes)", 1, 50, 5)

enable_sahi = st.sidebar.checkbox("Activer SAHI", value=use_sahi_default)
if not enable_sahi: st.session_state["sahi_video_confirmed"] = False

# --- 3. Fonctions Cache & Chargement ---

@st.cache_resource
def load_yolo_model(model_path):
    return YOLO(model_path, task='detect')

@st.cache_resource
def load_sahi_model(model_path, conf):
    return AutoDetectionModel.from_pretrained(
        model_type='yolov8', model_path=model_path,
        confidence_threshold=conf, device='cpu')

if not os.path.exists(selected_model_path):
    st.error(f"❌ Modèle introuvable : {selected_model_path}")
    st.stop()

try:
    if enable_sahi:
        model = load_sahi_model(selected_model_path, conf_threshold)
    else:
        model = load_yolo_model(selected_model_path)
except Exception as e:
    st.error(f"Erreur chargement modèle: {e}")
    st.stop()

# --- 4. Fonctions de Traitement ---

def process_frame_common(frame, model, is_sahi, conf):
    """Logique de détection commune (Webcam & Vidéo)"""
    count = 0
    annotated_frame = frame
    boxes = []

    if is_sahi:
        # SAHI Logic
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = get_sliced_prediction(
            Image.fromarray(frame_rgb), model,
            slice_height=1024, slice_width=1024,
            overlap_height_ratio=0.1, overlap_width_ratio=0.1, verbose=0)
        preds = [p for p in result.object_prediction_list if p.category.id in [0, 1]]
        count = len(preds)
        for p in preds:
            bbox = p.bbox
            boxes.append((int(bbox.minx), int(bbox.miny), int(bbox.maxx), int(bbox.maxy)))
    else:
        # YOLO Standard Logic
        results = model.predict(frame, conf=conf, classes=[0, 1], verbose=False)
        
        count = len(results[0].boxes)
        if results[0].boxes.xyxy is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)  
    return count, boxes

def draw_boxes(frame, boxes, count, threshold):
    """Dessine les boîtes et change la couleur si alerte"""
    # Couleur : Vert si OK, Rouge si Alerte
    color = (0, 255, 0) if count <= threshold else (0, 0, 255)
    
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    # Label
    status = "NORMAL" if count <= threshold else "SURCHARGE"
    cv2.putText(frame, f"Count: {count} | {status}", (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    return frame

# --- 5. INTERFACE DASHBOARD ---

# Placeholders pour l'affichage Dashboard
kpi1, kpi2, kpi3 = st.columns(3)
my_kpi_actuel = kpi1.empty()
my_kpi_max = kpi2.empty()
my_kpi_moy = kpi3.empty()

st.markdown("---")
col_video, col_graph = st.columns([2, 1]) # 2/3 Vidéo, 1/3 Graph
video_placeholder = col_video.empty()
chart_placeholder = col_graph.empty()

# ==========================================
# LOGIQUE WEBCAM LIVE
# ==========================================
if source_type == "🔴 Webcam Direct" and scenario != "🚁 Drone (Air)":
    run_webcam = st.sidebar.checkbox("▶️ Lancer la Webcam", key="run_cam")
    
    if run_webcam:
        cap = cv2.VideoCapture(0)
        
        # Variables pour la Data
        frame_counter = 0
        SKIP_FRAMES = 5
        last_boxes = []
        current_count = 0
        
        # Historique pour le graphique
        data_history = {"Temps": [], "Personnes": []}
        start_time = time.time()
        max_people = 0

        while run_webcam:
            ret, frame = cap.read()
            if not ret: break
            frame_counter += 1
            
            # --- 1. DETECTION (avec Frame Skipping) ---
            if frame_counter % (SKIP_FRAMES + 1) == 0 or frame_counter == 1:
                current_count, last_boxes = process_frame_common(frame, model, enable_sahi, conf_threshold)
            
            # --- 2. DESSIN ---
            frame = draw_boxes(frame, last_boxes, current_count, THRESHOLD_ALERT)
            
            # --- 3. MISE A JOUR DATA (Toutes les secondes environ) ---
            elapsed = time.time() - start_time
            if frame_counter % 10 == 0: # Mise à jour graph toutes les 10 frames
                data_history["Temps"].append(round(elapsed, 1))
                data_history["Personnes"].append(current_count)
                
                # Garder seulement les 60 derniers points (fenêtre glissante)
                if len(data_history["Temps"]) > 60:
                    data_history["Temps"].pop(0)
                    data_history["Personnes"].pop(0)

                # Calcul KPIs
                max_people = max(max_people, current_count)
                avg_people = sum(data_history["Personnes"]) / len(data_history["Personnes"]) if data_history["Personnes"] else 0
                
                # Update UI Dashboard
                df = pd.DataFrame(data_history)
                chart_placeholder.line_chart(df.set_index("Temps"))
                
                my_kpi_actuel.metric("👥 Actuel", current_count, delta_color="inverse" if current_count > THRESHOLD_ALERT else "normal")
                my_kpi_max.metric("🔥 Record", max_people)
                my_kpi_moy.metric("📊 Moyenne", round(avg_people, 1))

            # Affichage Vidéo
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

        cap.release()

# ==========================================
# LOGIQUE FICHIER VIDÉO
# ==========================================
elif source_type == "📁 Fichier Vidéo":
    uploaded_file = st.sidebar.file_uploader("Vidéo", type=['mp4', 'avi', 'mov'])
    
    if uploaded_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        
        if st.sidebar.button("Traiter la vidéo"):
            cap = cv2.VideoCapture(tfile.name)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            
            # Setup fichier sortie
            out_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
            out = cv2.VideoWriter(out_file, cv2.VideoWriter_fourcc(*'avc1'), fps, (width, height))
            
            frame_counter = 0
            SKIP = 5 if not enable_sahi else 8
            last_boxes = []
            curr = 0
            data_hist = [] 
            
            progress = st.progress(0)
            
            chart_placeholder = col_graph.empty()
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                frame_counter += 1
                
                # Detection
                if frame_counter % (SKIP + 1) == 0 or frame_counter == 1:
                    curr, last_boxes = process_frame_common(frame, model, enable_sahi, conf_threshold)
                
                # Dessin
                frame = draw_boxes(frame, last_boxes, curr, THRESHOLD_ALERT)
                out.write(frame)
                
                # Update CSV/Graph
                if frame_counter % fps == 0:
                    seconds = round(frame_counter / fps, 2)
                    data_hist.append({
                        "Temps (sec)": seconds, 
                        "Personnes": curr
                    })
                    
                    df_live = pd.DataFrame(data_hist)
                    chart_placeholder.line_chart(df_live.set_index("Temps (sec)"))
                    
                    my_kpi_actuel.metric("👥 Vidéo", curr)

                # Affichage
                if frame_counter % 20 == 0:
                    video_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)

            cap.release()
            out.release()
            progress.progress(100)
            
            st.success("Terminé !")
            
            with open(out_file, "rb") as f:
                st.download_button("📥 Télécharger Vidéo", f, "resultat.mp4")
            
            if data_hist:
                df_final = pd.DataFrame(data_hist)
                csv = df_final.to_csv(index=False).encode('utf-8')
                st.download_button("📊 Télécharger Rapport (CSV)", data=csv, file_name="data_analyse.csv", mime="text/csv")

# ==========================================
# LOGIQUE IMAGE (NEW)
# ==========================================
elif source_type == "📷 Image":
    uploaded_file = st.sidebar.file_uploader("Chargez une image", type=['jpg', 'jpeg', 'png', 'bmp'])

    if uploaded_file:
        # 1. Chargement de l'image
        image_pil = Image.open(uploaded_file)
        
        # Conversion PIL (RGB) vers OpenCV (BGR)
        frame = np.array(image_pil)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        with st.spinner('Analyse en cours...'):
            # 2. Détection
            count, boxes = process_frame_common(frame, model, enable_sahi, conf_threshold)
            
            # 3. Dessin des boîtes
            annotated_frame = draw_boxes(frame, boxes, count, THRESHOLD_ALERT)

            # 4. Affichage (BGR -> RGB)
            video_placeholder.image(annotated_frame, channels="BGR", use_container_width=True)

            # 5. KPIs
            my_kpi_actuel.metric("👥 Détectés", count, delta_color="inverse" if count > THRESHOLD_ALERT else "normal")
            st.caption("ℹ️ Mode Image : Analyse unique effectuée.")

else:
    st.info("👈 Configurez la source dans la barre latérale.")