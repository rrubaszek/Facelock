import numpy as np
import torch
import torch.nn as nn
import torch.transforms as T
from feat.identity_detectors.facenet.facenet_model import InceptionResnetV1
from huggingface_hub import hf_hub_download

from config import settings

device = settings.device
weights = settings.model_dir / "facenet_20180402_114759_vggface2.pth"

def load_model():
    if not weights.exists():
        raise FileNotFoundError(
            f"Model weights not found at {weights}. "
            "Run: curl -L https://huggingface.co/py-feat/facenet/resolve/main/"
            "facenet_20180402_114759_vggface2.pth -o facelock/models/weights/facenet_vggface2.pth"
        )

    model = InceptionResnetV1(
                pretrained=None,
                classify=False,
                num_classes=None,
                dropout_prob=0.6,
                device=device,
            )
    
    model.logits = nn.Linear(512, 8631)
    state_dict = torch.load(weights, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    
    model.eval()
    model.to(device)
    
    return model

def identify():
    identity_detector = load_model()
    face_image = settings.images_dir / "IMG_6828.JPEG"
    
    preprocess = T.compose([
        T.resize((160,160)),
        T.ToTensor(),
        T.Normalize(mean=[0.5,0.5,0.5],
                    std=[0.5,0.5,0.5])
    ])
    
    face_tensor = preprocess(face_image).unsqueeze(0).to(device)
    identity_embeddings = identity_detector.forward(face_tensor)
    return identity_embeddings
    
def main():
    embeddings = identify()
    print(embeddings)
    
if __name__ == "__main__":
    main()
