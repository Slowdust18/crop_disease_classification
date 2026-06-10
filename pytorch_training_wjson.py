import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import json  # ✅ Added JSON import
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from pytorch_se_resnet import SEResNetLite 

# --- Configuration ---
DATA_DIR = os.path.join(os.getcwd(), 'dataset_fixed')
IMG_SIZE = 128
BATCH_SIZE = 16 
EPOCHS = 50
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_SAVE_NAME = 'best_se_resnet_pytorch_mapped.pth' # ✅ Consistent filename
MAPPING_SAVE_NAME = 'pytorch_class_indices.json'      # ✅ Consistent mapping name

def train():
    print(f"🚀 PyTorch Training on: {DEVICE}")

    # 1. Augmentation 
    # ✅ ADDED Normalize: Essential for ResNet stability and matching inference
    train_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(10), 
        transforms.RandomAffine(degrees=0, scale=(0.9, 1.1)), 
        transforms.ToTensor(), 
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 2. Load Data
    print("Loading datasets...")
    train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, 'train'), transform=train_transforms)
    val_ds = datasets.ImageFolder(os.path.join(DATA_DIR, 'val'), transform=val_transforms)
    test_ds = datasets.ImageFolder(os.path.join(DATA_DIR, 'test'), transform=val_transforms)

    # ---------------------------------------------------------
    # ✅ STEP: SAVE THE CLASS MAPPING (Crucial for Paper)
    # ---------------------------------------------------------
    # train_ds.class_to_idx is a dictionary: {'blackgram_healthy': 0, ...}
    print(f"✅ Detected {len(train_ds.classes)} classes.")
    
    with open(MAPPING_SAVE_NAME, 'w') as f:
        json.dump(train_ds.class_to_idx, f)
    
    print(f"📝 Class mapping saved to {MAPPING_SAVE_NAME}")
    # ---------------------------------------------------------

    # DataLoaders
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # 3. Initialize Model
    model = SEResNetLite(num_classes=len(train_ds.classes)).to(DEVICE)
    
    # Loss & Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=4)

    # 4. Training Loop
    best_acc = 0.0
    patience = 10
    early_stop_counter = 0

    print("\n🔹 Starting Training...")
    
    for epoch in range(EPOCHS):
        start = time.time()
        
        # --- Train ---
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        train_acc = 100 * correct / total
        avg_train_loss = train_loss / len(train_loader)

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_acc = 100 * correct / total
        avg_val_loss = val_loss / len(val_loader)
        
        epoch_time = time.time() - start
        
        # --- Logging ---
        print(f"Epoch [{epoch+1}/{EPOCHS}] "
              f"Time: {epoch_time:.0f}s | "
              f"Loss: {avg_train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"Val Loss: {avg_val_loss:.4f} Val Acc: {val_acc:.2f}%")

        # --- Scheduler Step ---
        scheduler.step(avg_val_loss)

        # --- Early Stopping & Checkpointing ---
        if val_acc > best_acc:
            best_acc = val_acc
            early_stop_counter = 0
            # ✅ Save to the consistent filename
            torch.save(model.state_dict(), MODEL_SAVE_NAME) 
            print("💾 Best model saved!")
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print("🛑 Early stopping triggered.")
                break

    # 5. Final Evaluation
    print("\nEvaluating on Test Set...")
    # ✅ Load from the consistent filename
    model.load_state_dict(torch.load(MODEL_SAVE_NAME)) 
    model.eval()
    
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f"✅ Final Test Accuracy: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    train()