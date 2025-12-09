from app import app
from flask import request, jsonify
import torch
from utils import check_best, preprocess, get_embedding, SiameseArcFace
import numpy as np
import cv2
import os
import secrets
from joblib import load
from insightface.app import FaceAnalysis
import tempfile
import time
from datetime import datetime
import json
#from facenet_pytorch import InceptionResnetV1

clasificador_name = 'clasificador_caras.joblib'
clasificador = load(clasificador_name)
#model = SiameseArcFace()
model = FaceAnalysis(name='buffalo_l', root='./models')
model.prepare(ctx_id=0, det_size=(640,640))

# Function to load threshold from system state
def load_threshold():
    try:
        with open('../system_state.json', 'r') as f:
            state = json.load(f)
            return state.get('recognition_threshold', 0.3)
    except:
        return 0.3  # Default fallback


@app.route('/facecc/facecc-ia/predict', methods=['POST'])    
def identify_face():
    t0 = time.time()
    file = request.files['file']
    img_bytes = file.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    img_cv2 = cv2.imdecode(nparr, cv2.COLOR_BGR2RGB)

    t1 = time.time()
    # Generate face embedding using InsightFace
    embedding = get_embedding(model, img_cv2)

    if embedding is None:
        return jsonify({"name": "No face detected", "error": True}), 400

    t2 = time.time()
    
    # Get detailed match results with top-k candidates
    K_TOP_MATCHES = 3  # Configurable: number of top matches to log
    threshold = load_threshold()  # Load current threshold from config
    result = check_best(clasificador, embedding, threshold=threshold, top_k=K_TOP_MATCHES)
    
    t3 = time.time()
    
    # Log to file with detailed information
    log_path = os.path.join('..', 'logs', 'recognition.log')
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # Build log entry with top-k matches
    log_lines = []
    log_lines.append(f"{'='*80}")
    log_lines.append(f"[{timestamp}] Recognition Event")
    log_lines.append(f"Result: {result['name']}")
    log_lines.append(f"Confidence: {result.get('confidence', 0):.4f} | Threshold: {threshold:.2f}")
    log_lines.append(f"Timing: Embed={int((t2-t1)*1000)}ms | Match={int((t3-t2)*1000)}ms | Total={int((t3-t0)*1000)}ms")
    
    if 'top_matches' in result:
        log_lines.append(f"\nTop {K_TOP_MATCHES} Matches:")
        for i, match in enumerate(result['top_matches'], 1):
            log_lines.append(f"  {i}. {match['name']:<30} Prob: {match['probability']:.4f}")
    
    log_lines.append("")
    
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write('\n'.join(log_lines) + '\n')
    
    # Console output (simplified)
    print(f"[PREDICT] {result['name']} (conf: {result.get('confidence', 0):.3f}) | "
          f"Embed: {int((t2-t1)*1000)}ms | Match: {int((t3-t2)*1000)}ms | Total: {int((t3-t0)*1000)}ms")

    return jsonify(result)


@app.route('/facecc/facecc-ia/embed', methods=['POST'])
def generate_embedding():
    """Generate embedding for admin face registration"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400

    file = request.files['file']
    temp_path = None

    try:
        # Guardar archivo temporal
        temp_dir = tempfile.gettempdir()
        temp_filename = f"{secrets.token_hex(8)}.jpg"
        temp_path = os.path.join(temp_dir, temp_filename)
        file.save(temp_path)

        # Leer imagen como BGR
        img_bgr = cv2.imread(temp_path)
        if img_bgr is None:
            return jsonify({'error': 'Invalid image'}), 400

        # Convertir a tensor y obtener embedding
        img_tensor = preprocess(img_bgr)

        with torch.no_grad():
            model.eval()
            embedding = model.backbone(img_tensor)
            embedding = embedding.squeeze().cpu().numpy().tolist()  # serializable

        # Borrar imagen temporal
        os.remove(temp_path)

        return jsonify({'embedding': embedding})
        
    except ValueError as e:
        # DeepFace raises ValueError when no face detected
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        return jsonify({'error': 'No face detected in image'}), 400
        
    except Exception as e:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        print(f"Error generating embedding: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == "__main__":
    app.run(port=7002, debug=True)