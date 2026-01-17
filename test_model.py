# test_model.py
import torch
from torchvision import models, transforms
from PIL import Image
import os

# Charger le modèle
print("📂 Chargement du modèle...")
model = models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("models/fire_classifier.pth", map_location=torch.device('cpu')))
model.eval()
print("✅ Modèle chargé !")

# Transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Tester une image (remplace par un chemin réel)
image_path = "datasets_detec/Data/Test_Data/Non_Fire/NF_10.jpg"

if not os.path.exists(image_path):
    print(f"❌ Fichier introuvable : {image_path}")
else:
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)
    
    with torch.no_grad():
        output = model(tensor)
        prob = torch.softmax(output, dim=1)[0]
        is_fire = prob[1] > 0.5
        confidence = prob[1].item()
    
    print(f"🔥 Résultat : {'FEU' if is_fire else 'PAS DE FEU'} (confiance : {confidence:.2%})")