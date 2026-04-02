import numpy as np
import torch
import torch.nn as nn
import torch.transforms as T
from feat.identity_detectors.facenet.facenet_model import InceptionResnetV1
from huggingface_hub import hf_hub_download

from config import settings

device = settings.device
identity_detector = InceptionResnetV1(
            pretrained=None,
            classify=False,
            num_classes=None,
            dropout_prob=0.6,
            device=device,
        )
identity_detector.logits = nn.Linear(512, 8631)
identity_model_file = hf_hub_download(repo_id='py-feat/facenet', filename="facenet_20180402_114759_vggface2.pth")
identity_detector.load_state_dict(torch.load(identity_model_file, map_location=device))
identity_detector.eval()
identity_detector.to(device)

face_image = settings.images_dir / "IMG_6828.JPEG"

preprocess = T.Compose([
    T.Resize((160, 160)),
    T.ToTensor(),                    
    T.Normalize(mean=[0.5,0.5,0.5],
                std=[0.5,0.5,0.5])
])

face_tensor = preprocess(face_image).unsqueeze(0)

# 512 dimensional Facial Embeddings
identity_embeddings = identity_detector.forward(face_tensor)
print(identity_embeddings)
