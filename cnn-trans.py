# Hybrid CNN-Transformer for Crop Disease Classification (PyTorch)
# Importing modules

import os
import random
from glob import glob
from tqdm import tqdm
import json
import numpy as np
import pandas as pd
from PIL import Image
from math import inf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from torchvision.models import resnet18,mobilenet_v2


#Reading from the dataset
df = pd.read_csv("Data/train.csv")
print(df.columns)


# =============== CONFIG ===============
DATA_DIR = "Data"  # adjust if different
IMAGE_DIR = os.path.join(DATA_DIR, "train_images")
CSV_PATH = os.path.join(DATA_DIR, "train.csv")
JSON_PATH = os.path.join(DATA_DIR, "label_num_to_disease_map.json")
IMAGE_SIZE = 224
BATCH_SIZE = 64
NUM_EPOCHS = 6
LR = 3e-4
NUM_WORKERS = 2
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)
df = pd.read_csv(CSV_PATH)  # columns: image,label
with open(JSON_PATH, "r") as f:
    label_map = json.load(f)


#Filterimg the dataset
av_img = set(os.listdir(IMAGE_DIR))
print(len(av_img))

df = df[df["image_id"].isin(av_img)].reset_index(drop=True)
print("After filtering, dataset size:", len(df))


class CropDiseaseDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["image_id"].strip()) 
        label = int(row["label"])
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label
    



class HybridCNNTransformer(nn.Module):
    def __init__(self, num_classes, d_model=512, nhead=8, num_layers=3):
        super().__init__()

        # CNN backbone (drop avgpool & fc)
        mobilenet = mobilenet_v2(weights=None)
        self.cnn_backbone = mobilenet.features 

        self.proj = nn.Linear(1280, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, batch_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Classification head
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        # CNN feature extraction
        features = self.cnn_backbone(x)        
        B, C, H, W = features.shape

        # Flatten spatial dimensions
        features = features.view(B, C, H * W)    
        features = features.permute(2, 0, 1)     

        # Project channels → d_model
        features = self.proj(features)           

        # Transformer
        out = self.transformer(features)        

        # Global average pooling
        out = out.mean(dim=0)                    

        # Final classification
        logits = self.fc(out)                    
        return logits

    



# Define transforms
transform_train = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

transform_val = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

train_df, val_df = train_test_split(
    df,
    test_size=0.15,
    random_state=42,
    stratify=df["label"]
)


train_dataset = CropDiseaseDataset(train_df, IMAGE_DIR, transform=transform_train)
val_dataset   = CropDiseaseDataset(val_df, IMAGE_DIR, transform=transform_val)
print("yay")
targets = [train_dataset[i][1] for i in range(len(train_dataset))]  #Very inefficient
class_counts = np.bincount(targets)
class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
sample_weights = [class_weights[t] for t in targets]

sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

print("yay2")
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    num_workers=2,
    pin_memory=True,
    sampler = sampler
)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)


print("Number of training samples:", len(train_dataset))
print("Number of validation samples:", len(val_dataset))




def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(SEED)

#To find image files and class names
def find_image_files(base_dir):
    classes = []
    file_list = []
    for root, dirs in os.walk(base_dir):
        # skip the root dataset directory itself if it contains non-image files
        for d in dirs:
            dpath = os.path.join(root, d)
        # look for images in subfolders
        break
    # assume classes are immediate subfolders
    classes = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))])
    for cls in classes:
        imgs = glob(os.path.join(base_dir, cls, "*"))
        for i in imgs:
            if os.path.isfile(i):
                file_list.append((i, cls))
    return file_list, classes

file_list, classes = find_image_files(DATA_DIR)
print("Found classes:", classes)
print("Number of images found:", len(file_list))


class ImageFolderDataset(Dataset):
    def __init__(self, items, class_to_idx, transform=None):
        self.items = items
        self.transform = transform
        self.class_to_idx = class_to_idx

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, cls = self.items[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = self.class_to_idx[cls]
        return image, label
    


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss=0.0
    correct = 0
    total = 0
    for images, labels in tqdm(loader):
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    #Program debug
    for images, labels in tqdm(loader, desc="Training"):
        images = images.to(device)
        labels = labels.to(device, dtype=torch.long)

        logits = model(images)

    # Debug shapes and ranges
        print("Logits shape:", logits.shape)       # [B, num_classes]
        print("Labels shape:", labels.shape)       # [B]
        print("Unique labels in batch:", labels.unique())

        loss = criterion(logits, labels)
    return running_loss / total, correct/total

def validate(model, loader, criterion, device):
    model.eval()
    running_loss=0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in tqdm(loader):
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            running_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    if total==0:
        return 0,0,[],[]
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    return running_loss/total, correct/total, all_preds, all_labels


from torchvision.models import resnet18
import torch.nn as nn

# Create a ResNet18 backbone with random initialization (no internet needed)
resnet = resnet18(weights=None)
num_classes = df["label"].nunique()

# Create your Hybrid CNN-Transformer model
model = HybridCNNTransformer(num_classes=num_classes, d_model=256, nhead=8, num_layers=3).to(DEVICE)

# Replace the CNN backbone manually
model.cnn_backbone = nn.Sequential(
    resnet.conv1,
    resnet.bn1,
    resnet.relu,
    resnet.maxpool,
    resnet.layer1,
    resnet.layer2,
    resnet.layer3,
    resnet.layer4
)

# Optionally freeze early CNN layers
for name, p in model.cnn_backbone.named_parameters():
    if "layer1" in name or "layer2" in name:
        p.requires_grad = False


class_counts = [138, 275, 1654, 1654, 325] 

weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)   # inverse frequency
weights = weights / weights.sum()                               # normalize to sum=1
weights = weights.to(DEVICE)   
   
# Optimizer and loss
optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss(weight=class_weights.to("cuda" if torch.cuda.is_available() else "cpu"))


#Listing all files in imgdir
import os
image_files = set(os.listdir(IMAGE_DIR))  

#CSV filter for only existing images
df = pd.read_csv(CSV_PATH)
df = df[df['image_id'].isin(image_files)].reset_index(drop=True)
df["label"] = df["label"].astype("category").cat.codes
num_classes = df["label"].nunique()
model = HybridCNNTransformer(num_classes=num_classes, d_model=512, nhead=8, num_layers=3).to(DEVICE)
print("Number of valid images:", len(df))

save_path = "cnn_transformer.pth"

if __name__ == "__main__":
    best_val_acc = 0.0
    last_val_acc = 0.0  # <-- keep track of the last epoch's val_acc

    for epoch in range(NUM_EPOCHS):
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}")

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss, val_acc, val_preds, val_labels = validate(model, val_loader, criterion, DEVICE)

        print(f" Train loss: {train_loss:.4f} acc: {train_acc:.4f}")
        print(f" Val   loss: {val_loss:.4f} acc: {val_acc:.4f}")

        last_val_acc = val_acc  # <-- update each epoch

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "classes": classes
            }, save_path)
            print("Saved best model.")

    print("Best val acc:", best_val_acc)
    print("Last val acc:", last_val_acc)

#============================================================================
classes = df['label'].unique().tolist()  # or sorted if order matters
torch.save({
    "model_state": model.state_dict(),
    "optimizer_state": optimizer.state_dict(),
    "classes": classes
}, save_path)

#=================================================================================
# Classification Report

if __name__ == "__main__":
    checkpoint = torch.load(save_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])

    classes = [
    "Cassava Bacterial Blight (CBB)",
    "Cassava Brown Streak Disease (CBSD)",
    "Cassava Green Mottle (CGM)",
    "Cassava Mosaic Disease (CMD)",
    "Healthy"
]
    model.eval()
    _, _, preds, labels = validate(model, val_loader, criterion, DEVICE)
    print("Classification Report:")
    print(classification_report(labels, preds,labels = [0,1,3,3,4], target_names=classes))
