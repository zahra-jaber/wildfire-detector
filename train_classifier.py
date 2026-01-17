# train_classifier.py
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm

# ======================
# ÉTAPE 1 : Nettoyage automatique du dataset
# ======================

def clean_images(folder_path):
    """Vérifie et supprime les images corrompues dans un dossier"""
    if not os.path.exists(folder_path):
        print(f"⚠️ Dossier introuvable : {folder_path}")
        return
    
    print(f"🔍 Vérification des images dans : {folder_path}")
    corrupted = []
    
    for f in os.listdir(folder_path):
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            path = os.path.join(folder_path, f)
            try:
                img = Image.open(path)
                img.verify()  # Vérifie que l'image est valide
                # Recharge pour s'assurer qu'elle peut être ouverte
                img = Image.open(path).convert("RGB")
                print(f"✅ {f} est valide")
            except Exception as e:
                print(f"❌ {f} est corrompu : {e}")
                corrupted.append(path)
    
    if corrupted:
        print(f"\n🗑️ Suppression de {len(corrupted)} images corrompues...")
        for path in corrupted:
            try:
                os.remove(path)
                print(f"   ➡️ Supprimé : {path}")
            except Exception as e:
                print(f"   ❌ Impossible de supprimer {path} : {e}")
    else:
        print("🎉 Aucune image corrompue trouvée !")

# Nettoyage des dossiers
TRAIN_FIRE_DIR = "datasets_detec/Data/Train_Data/Fire"
TRAIN_NON_FIRE_DIR = "datasets_detec/Data/Train_Data/Non_Fire"
TEST_FIRE_DIR = "datasets_detec/Data/Test_Data/Fire"
TEST_NON_FIRE_DIR = "datasets_detec/Data/Test_Data/Non_Fire"

for folder in [TRAIN_FIRE_DIR, TRAIN_NON_FIRE_DIR, TEST_FIRE_DIR, TEST_NON_FIRE_DIR]:
    clean_images(folder)

print("\n✅ Nettoyage terminé !\n")

# ======================
# ÉTAPE 2 : Configuration des chemins
# ======================
TRAIN_DIR = "datasets_detec/Data/Train_Data"
TEST_DIR = "datasets_detec/Data/Test_Data"
MODEL_SAVE_PATH = "models/fire_classifier.pth"

os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

# Vérification des dossiers
if not os.path.exists(TRAIN_DIR):
    raise FileNotFoundError(f"❌ Dossier introuvable : {TRAIN_DIR}")
if not os.path.exists(TEST_DIR):
    raise FileNotFoundError(f"❌ Dossier introuvable : {TEST_DIR}")

print("✅ Chemins vérifiés avec succès !")

# ======================
# Transformations
# ======================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ======================
# Dataset personnalisé
# ======================
class FireDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.images = []
        self.labels = []

        # Dossier "Fire"
        fire_dir = os.path.join(root_dir, "Fire")
        if os.path.exists(fire_dir):
            for f in os.listdir(fire_dir):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.images.append(os.path.join(fire_dir, f))
                    self.labels.append(1)  # 1 = feu
        else:
            print(f"⚠️ Dossier 'Fire' non trouvé dans {root_dir}")

        # Dossier "Non_Fire"
        non_fire_dir = os.path.join(root_dir, "Non_Fire")
        if os.path.exists(non_fire_dir):
            for f in os.listdir(non_fire_dir):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.images.append(os.path.join(non_fire_dir, f))
                    self.labels.append(0)  # 0 = pas de feu
        else:
            print(f"⚠️ Dossier 'Non_Fire' non trouvé dans {root_dir}")

        print(f"📊 Dataset chargé : {len(self.images)} images ({sum(self.labels)} feux, {len(self.labels) - sum(self.labels)} sans feu)")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        try:
            img = Image.open(img_path).convert("RGB")
            if self.transform:
                img = self.transform(img)
            return img, label
        except Exception as e:
            print(f"❌ Erreur de chargement : {img_path} - {e}")
            return torch.zeros(3, 224, 224), 0

# ======================
# Chargement des données
# ======================
print("📂 Chargement du dataset...")
train_dataset = FireDataset(TRAIN_DIR, transform=transform)
test_dataset = FireDataset(TEST_DIR, transform=transform)

if len(train_dataset) == 0:
    raise ValueError("❌ Aucune image trouvée dans le dataset d'entraînement !")

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)

# ======================
# Modèle (ResNet18 pré-entraîné)
# ======================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Utilisation de : {DEVICE}")

model = models.resnet18(weights="IMAGENET1K_V1")
model.fc = nn.Linear(model.fc.in_features, 2)  # 2 classes : feu / pas de feu
model = model.to(DEVICE)

# ======================
# Optimiseur et critère
# ======================
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

# ======================
# Entraînement
# ======================
EPOCHS = 5
print(f"🧠 Début de l'entraînement sur {len(train_dataset)} images...")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    correct = 0
    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = outputs.argmax(dim=1)
        correct += pred.eq(labels).sum().item()
    
    train_acc = 100. * correct / len(train_dataset)
    print(f"Loss: {total_loss/len(train_loader):.4f}, Train Accuracy: {train_acc:.2f}%")

# ======================
# Évaluation sur le test
# ======================
model.eval()
correct = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        pred = outputs.argmax(dim=1)
        correct += pred.eq(labels).sum().item()

test_acc = 100. * correct / len(test_dataset)
print(f"\n✅ Précision finale sur le test : {test_acc:.2f}%")

# ======================
# Sauvegarde du modèle
# ======================
torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"💾 Modèle sauvegardé : {MODEL_SAVE_PATH}")