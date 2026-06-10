import os
import time
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from PIL import Image

# --- IMPORT YOUR PYTORCH ARCHITECTURE ---
# (Ensure pytorch_se_resnet.py is in the same folder)
from pytorch_se_resnet import SEResNetLite

# ==========================================
# CONFIGURATION
# ==========================================
DATA_DIR = os.path.join(os.getcwd(), 'dataset_fixed')
TEST_DIR = os.path.join(DATA_DIR, 'test')

# PyTorch Paths
PT_MODEL_PATH = "best_se_resnet_pytorch_mapped.pth"
PT_JSON_PATH = "pytorch_class_indices.json"

# TensorFlow Paths
TF_MODEL_PATH = "se_resnet_lite_wjson.keras"
TF_JSON_PATH = "tf_class_indices.json"

REPORT_FILE = "final_paper_report.txt"
PLOT_FILE = "model_comparison_plots.png"

# ==========================================
# UTILITY FUNCTIONS
# ==========================================
def get_model_size_mb(path):
    if os.path.exists(path):
        return os.path.getsize(path) / (1024 * 1024)
    return 0.0

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

# ==========================================
# 1. EVALUATE PYTORCH MODEL
# ==========================================
def evaluate_pytorch():
    print("\n🔵 STARTING PYTORCH EVALUATION...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Map
    class_to_idx = load_json(PT_JSON_PATH)
    classes = sorted(class_to_idx, key=class_to_idx.get) # Ensure 0,1,2 order
    
    # Load Data (Note the Normalization!)
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    test_ds = datasets.ImageFolder(TEST_DIR, transform=transform)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)

    # Load Model
    model = SEResNetLite(num_classes=len(classes))
    model.load_state_dict(torch.load(PT_MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

    # Get Params
    total_params = sum(p.numel() for p in model.parameters())
    
    # Inference & Metrics
    y_true = []
    y_pred = []
    
    start_time = time.time()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
    total_time = time.time() - start_time
    
    # Profiling Speed (Single Image Latency)
    dummy_input = torch.randn(1, 3, 128, 128).to(device)
    # Warmup
    for _ in range(10): _ = model(dummy_input)
    # Test
    t0 = time.time()
    for _ in range(100): _ = model(dummy_input)
    fps = 100 / (time.time() - t0)

    return {
        "framework": "PyTorch",
        "accuracy": accuracy_score(y_true, y_pred),
        "report": classification_report(y_true, y_pred, target_names=classes, digits=4),
        "matrix": confusion_matrix(y_true, y_pred),
        "classes": classes,
        "params": total_params,
        "size_mb": get_model_size_mb(PT_MODEL_PATH),
        "fps": fps,
        "total_inference_time": total_time
    }

# ==========================================
# 2. EVALUATE TENSORFLOW MODEL
# ==========================================
def evaluate_tensorflow():
    print("\n🟠 STARTING TENSORFLOW EVALUATION...")
    
    # GPU Fix
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus: tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e: print(e)

    # Load Map
    class_to_idx = load_json(TF_JSON_PATH)
    # Invert dictionary if needed or sort keys. 
    # Usually TF saves {'Apple': 0}, so we sort by value.
    classes = sorted(class_to_idx, key=class_to_idx.get)

    # Load Model
    model = tf.keras.models.load_model(TF_MODEL_PATH)
    
    # Load Data Manually to control order and preprocessing perfectly
    # (We iterate folder using 'classes' list to ensure match)
    y_true = []
    y_pred_probs = []
    
    print("   Loading and processing test images...")
    processed_images = []
    batch_labels = []
    
    # We walk through folders in the exact order of 'classes'
    for idx, class_name in enumerate(classes):
        class_dir = os.path.join(TEST_DIR, class_name)
        if not os.path.exists(class_dir): continue
        
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            if not img_path.lower().endswith(('.png', '.jpg', '.jpeg')): continue
            
            # Preprocessing (Standard Resizing + Rescaling)
            img = tf.keras.utils.load_img(img_path, target_size=(128, 128))
            img_arr = tf.keras.utils.img_to_array(img)
            img_arr = img_arr / 255.0  # <--- CRITICAL: TF Normalization
            
            processed_images.append(img_arr)
            y_true.append(idx)

    # Batch Prediction for Speed
    processed_images = np.array(processed_images)
    y_true = np.array(y_true)
    
    start_time = time.time()
    y_pred_probs = model.predict(processed_images, batch_size=32, verbose=0)
    total_time = time.time() - start_time
    
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Params
    total_params = model.count_params()

    # Profiling Speed
    dummy_input = tf.random.normal((1, 128, 128, 3))
    # Warmup
    for _ in range(10): _ = model(dummy_input)
    # Test
    t0 = time.time()
    for _ in range(100): _ = model(dummy_input)
    fps = 100 / (time.time() - t0)

    return {
        "framework": "TensorFlow",
        "accuracy": accuracy_score(y_true, y_pred),
        "report": classification_report(y_true, y_pred, target_names=classes, digits=4),
        "matrix": confusion_matrix(y_true, y_pred),
        "classes": classes,
        "params": total_params,
        "size_mb": get_model_size_mb(TF_MODEL_PATH),
        "fps": fps,
        "total_inference_time": total_time
    }

# ==========================================
# 3. MAIN EXECUTION & REPORTING
# ==========================================
if __name__ == "__main__":
    
    # --- Run Evaluations ---
    pt_results = evaluate_pytorch()
    tf_results = evaluate_tensorflow()

    # --- Generate Text Report ---
    print(f"\n📝 Writing report to {REPORT_FILE}...")
    with open(REPORT_FILE, "w") as f:
        f.write("="*60 + "\n")
        f.write("       CROP DISEASE MODEL COMPARISON REPORT\n")
        f.write("="*60 + "\n\n")
        
        # 1. High Level Summary
        f.write("1. PERFORMANCE SUMMARY\n")
        f.write("-" * 30 + "\n")
        f.write(f"{'Metric':<20} | {'PyTorch':<15} | {'TensorFlow':<15}\n")
        f.write("-" * 56 + "\n")
        f.write(f"{'Test Accuracy':<20} | {pt_results['accuracy']:.4%}        | {tf_results['accuracy']:.4%}\n")
        f.write(f"{'Total Parameters':<20} | {pt_results['params']:,}        | {tf_results['params']:,}\n")
        f.write(f"{'Model Size (MB)':<20} | {pt_results['size_mb']:.2f} MB        | {tf_results['size_mb']:.2f} MB\n")
        f.write(f"{'Inference Speed':<20} | {pt_results['fps']:.2f} FPS        | {tf_results['fps']:.2f} FPS\n")
        f.write("-" * 56 + "\n\n")

        # 2. Detailed PyTorch Report
        f.write("2. PYTORCH DETAILED METRICS\n")
        f.write("-" * 30 + "\n")
        f.write(pt_results['report'])
        f.write("\n\n")

        # 3. Detailed TensorFlow Report
        f.write("3. TENSORFLOW DETAILED METRICS\n")
        f.write("-" * 30 + "\n")
        f.write(tf_results['report'])
        f.write("\n\n")

    # --- Generate Comparison Plots ---
    print(f"📊 Generating plots to {PLOT_FILE}...")
    fig, axes = plt.subplots(1, 2, figsize=(24, 10))

    # Plot PyTorch Matrix
    sns.heatmap(pt_results['matrix'], ax=axes[0], cmap='Blues', annot=False)
    axes[0].set_title(f"PyTorch Confusion Matrix\nAcc: {pt_results['accuracy']:.2%}")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    # Plot TensorFlow Matrix
    sns.heatmap(tf_results['matrix'], ax=axes[1], cmap='Greens', annot=False)
    axes[1].set_title(f"TensorFlow Confusion Matrix\nAcc: {tf_results['accuracy']:.2%}")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(PLOT_FILE)

    print("\n✅ DONE! Report and Plots generated successfully.")
    print(f"   > Report: {REPORT_FILE}")
    print(f"   > Plots:  {PLOT_FILE}")