import math,os,json,random, cv2
import torchvision.transforms as T
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1


class SiameseArcFace(nn.Module):
    def __init__(self,embedding_size=512, backbone_pretrained=True):
        super().__init__()

        # ResNet backbone (pre-entrenado)

        #in_features = backbone.fc.in_features
        #backbone.fc = nn.Identity()
        self.backbone = InceptionResnetV1(pretrained='vggface2').eval()

        # Layer para ajustar a embedding ArcFace
        self.embedding = nn.Linear(512, embedding_size)

        # Clasificador binario para similitud
        self.classifier = nn.Sequential(
            nn.Linear(embedding_size * 2, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )

        # 👉 Congelar el backbone (finetuning)
        for param in self.backbone.parameters():
            param.requires_grad = True

    def encode(self, img):
        with torch.no_grad():                      # backbone congelado
            feat = self.backbone(img)
        emb = self.embedding(feat)                 # se entrena
        return F.normalize(emb, p=2, dim=1)

    def forward(self, img1, img2):
        emb1 = self.encode(img1)
        emb2 = self.encode(img2)

        pair = torch.cat([emb1, emb2], dim=1)
        logit = self.classifier(pair)              # 🔥 se entrena
        return logit.squeeze(), emb1, emb2

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor()
])
def preprocess(img_cv2):
    # img_cv2 viene de cv2.imread en BGR
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)  # convertir a PIL

    tensor = transform(img_pil)  # ahora sí funciona el transform
    tensor = tensor.unsqueeze(0)  # [1, 3, 112, 112]
    return tensor

def get_embedding(model,img):
    faces = model.get(img)
    if len(faces) == 0:
        return None

    emb = faces[0].embedding
    return emb


def check_best(clasificador, embedding, threshold=0.3, top_k=3):
    """
    Get best match and top-k candidates for detailed logging.
    
    Args:
        clasificador: Trained SVM classifier
        embedding: Face embedding vector
        threshold: Minimum probability threshold for positive match
        top_k: Number of top candidates to return
    
    Returns:
        dict with 'name', 'confidence', and 'top_matches' list
    """
    if embedding is None:
        return {"name": "No face detected", "confidence": 0.0, "top_matches": []}

    # Get prediction and probabilities
    pred = clasificador.predict([embedding])[0]
    probas = clasificador.predict_proba([embedding])[0]
    
    # Get class labels and sort by probability
    classes = clasificador.classes_
    top_indices = np.argsort(probas)[::-1][:top_k]  # Top-k indices
    
    # Load labels mapping (check embeddings/ first, then TUI_embeddings/)
    labels_path = os.path.join("embeddings", "labels.json")
    if not os.path.exists(labels_path):
        labels_path = os.path.join("TUI_embeddings", "labels.json")
    
    labels_dict = {}
    if os.path.exists(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            labels_dict = json.load(f)
    
    # Build top-k matches list
    top_matches = []
    for idx in top_indices:
        class_name = classes[idx]
        prob = float(probas[idx])
        
        # Resolve display name
        lookup_key = class_name if class_name.endswith(".npy") else f"{class_name}.npy"
        display_name = labels_dict.get(lookup_key, class_name.replace(".npy", ""))
        
        top_matches.append({
            "name": display_name,
            "probability": prob,
            "class": class_name
        })
    
    # Determine final result
    max_prob = float(probas.max())
    
    if max_prob < threshold:
        result_name = "Desconocido"
    else:
        lookup_key = pred if pred.endswith(".npy") else f"{pred}.npy"
        result_name = labels_dict.get(lookup_key, pred.replace(".npy", ""))
    
    return {
        "name": result_name,
        "confidence": max_prob,
        "top_matches": top_matches
    }
