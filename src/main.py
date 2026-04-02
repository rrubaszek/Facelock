# import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

from facenet_pytorch import InceptionResnetV1

from config import settings
# from visualize import plot_similarity_heatmap, plot_2d_reduction, plot_embedding_vector

device = settings.device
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

def identify():
    identity_detector = load_model()
    face_image_path = settings.images_dir / "IMG_6828.JPEG"

    if not face_image_path.exists():
        raise FileNotFoundError(f"Face image not found at {face_image_path}")

    face_image = Image.open(face_image_path).convert("RGB")

    preprocess = T.Compose([
        T.Resize((160,160)),
        T.ToTensor(),
        T.Normalize(mean=[0.5,0.5,0.5],
                    std=[0.5,0.5,0.5])
    ])

    face_tensor = preprocess(face_image).unsqueeze(0).to(device)
    identity_embeddings = identity_detector.forward(face_tensor)
    return identity_embeddings
    
def main():
    embeddings = identify()
    print(embeddings.shape)
    # plot_similarity_heatmap(embeddings.cpu().detach().numpy(), save_path="similarity_heatmap.png")
    # plot_embedding_vector(embeddings.cpu().detach().numpy(), save_path="embedding_vector.png")
    
if __name__ == "__main__":
    main()
