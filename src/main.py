# import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
import matplotlib.pyplot as plt

from PIL import Image
from typing import Dict

from facenet_pytorch import InceptionResnetV1

from mtcnn import MTCNN
from mtcnn.utils.images import load_image
from mtcnn.utils.plotting import plot

from config import settings
from qdrant_db import QdrantDB
# from visualize import plot_similarity_heatmap, plot_2d_reduction, plot_embedding_vector

device = settings.device
device_mtcnn = settings.device_mtcnn
weights = settings.model_dir / "facenet_20180402_114759_vggface2.pth"

def load_model():
    # Number of classes strictly matched to the vggface2 pretrained model    
    num_classes = 8631
    model = InceptionResnetV1(
                pretrained=None,
                classify=False,
                num_classes=num_classes,
                dropout_prob=0.6,
                device=device,
            )
    
    # We don't need to do this if pretrained is not None
    model.logits = nn.Linear(512, num_classes)
    state_dict = torch.load(weights, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    
    model.eval()
    model.to(device)
    
    return model


def find_faces(image_path: str) -> Dict:
    image = load_image(image_path)

    mtcnn = MTCNN(device=device_mtcnn)

    result = mtcnn.detect_faces(image, threshold_onet=0.85)

    plt.imshow(plot(image, result))
    plt.savefig('face_detection_result.png')
    plt.close()
    
    return result


def identify(image_name: str = None):
    face_image_path = settings.images_dir / image_name

    if not face_image_path.exists():
        raise FileNotFoundError(f"Face image not found at {face_image_path}")
    
    result = find_faces(str(face_image_path))
    
    face_box = result[0].get("box", None)
    if face_box is None:
        raise ValueError("No face detected in the image.")

    face_image = Image.open(face_image_path).convert("RGB")
    
    face_image = face_image.crop((face_box[0], 
                                  face_box[1], 
                                  face_box[0] + face_box[2], 
                                  face_box[1] + face_box[3]))  

    preprocess = T.Compose([
        T.Resize((160,160)),
        T.ToTensor(),
        T.Normalize(mean=[0.5,0.5,0.5],
                    std=[0.5,0.5,0.5]),
    ])

    face_tensor = preprocess(face_image).unsqueeze(0).to(device)
    
    identity_detector = load_model()
    identity_embeddings = identity_detector.forward(face_tensor)
    
    return identity_embeddings


def insert_new_face(image_name: str):
    db = QdrantDB()
    db.create_collection("face_embeddings")
    
    embeddings = identify(image_name)
    db.upsert("face_embeddings", embeddings.cpu().detach().numpy()[0].tolist())
    del db
    
def main():
    # insert_new_face("robert.JPEG")
    
    embeddings = identify("robert3.JPEG")
    
    db = QdrantDB()
    results = db.search("face_embeddings", embeddings.cpu().detach().numpy()[0].tolist())
    if results and results[0].score >= 0.6:
        user_id = results[0].id
        score = results[0].score
        print(f"Match: {user_id} ({score:.4f})")
    else:
        print("No match")
        
    del db
        
    # plot_similarity_heatmap(embeddings.cpu().detach().numpy(), save_path="similarity_heatmap.png")
    # plot_embedding_vector(embeddings.cpu().detach().numpy(), save_path="embedding_vector.png")
 
   
if __name__ == "__main__":
    main()
