"""
PERFECT Model Comparison Script - PyTorch vs TensorFlow
Comprehensive evaluation with FIXED Grad-CAM visualizations and proper testing

✅ Fixes all critical issues:
- Class mapping verification
- Preprocessing validation
- Fair inference timing
- HIGH-QUALITY Grad-CAM for both frameworks
- Robust error handling

USAGE: Configure variables below and run: python compare.py
"""

import os
import json
import time
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
import cv2

# PyTorch imports
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

# TensorFlow imports
import tensorflow as tf
from tensorflow import keras

# Metrics
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)

warnings.filterwarnings('ignore')

# ============================================================================
# 🔧 CONFIGURATION - EDIT THESE VARIABLES
# ============================================================================

# PyTorch Model Configuration
PYTORCH_MODEL_PATH = 'best_se_resnet_pytorch_mapped.pth'
PYTORCH_CLASS_MAP = 'pytorch_class_indices.json'

# TensorFlow Model Configuration
TENSORFLOW_MODEL_PATH = 'se_resnet_lite_wjson.keras'
TENSORFLOW_CLASS_MAP = 'tf_class_indices.json'

# Dataset Configuration
TEST_DATASET_DIR = 'test_all'

# Output Configuration
OUTPUT_DIR = 'Compare_results2'

# Model Configuration
IMG_SIZE = 128
BATCH_SIZE = 1  # Use 1 for fair timing comparison

# Preprocessing Mode - CRITICAL: Must match training!
# Options: 'imagenet' or 'simple'
PYTORCH_PREPROCESSING = 'imagenet'  # What was used in PyTorch training?
TENSORFLOW_PREPROCESSING = 'simple'  # What was used in TensorFlow training?

# Random seed for reproducibility
RANDOM_SEED = 42

# Number of Grad-CAM samples
NUM_GRADCAM_CORRECT = 10
NUM_GRADCAM_INCORRECT = 10

# ============================================================================
# END OF CONFIGURATION
# ============================================================================

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ============================================================================
# DATASET HANDLING
# ============================================================================

class TestDataset(Dataset):
    """Custom PyTorch dataset for test images"""

    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []
        self.class_to_idx = {}
        self.classes = []

        class_folders = sorted([d for d in self.root_dir.iterdir() if d.is_dir()])
        for idx, class_folder in enumerate(class_folders):
            class_name = class_folder.name
            self.classes.append(class_name)
            self.class_to_idx[class_name] = idx

            for img_path in class_folder.glob('*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    self.samples.append((str(img_path), idx, class_name))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, class_name = self.samples[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label, class_name, img_path


def extract_crop_disease(class_name):
    """Extract crop and disease from class name"""
    parts = class_name.split('_', 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return parts[0], 'unknown'


# ============================================================================
# PYTORCH MODEL ARCHITECTURE
# ============================================================================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block"""

    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class ResidualBlock(nn.Module):
    """Residual Block with SE module"""

    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.se = SEBlock(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += self.shortcut(x)
        out = torch.relu(out)
        return out


class SEResNetLite(nn.Module):
    """SE-ResNet Lite Architecture"""

    def __init__(self, num_classes):
        super(SEResNetLite, self).__init__()

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 64, blocks=2, stride=1)
        self.layer2 = self._make_layer(64, 128, blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, blocks=2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(256, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


# ============================================================================
# IMPROVED GRAD-CAM IMPLEMENTATIONS
# ============================================================================

class ImprovedGradCAMPyTorch:
    """Improved Grad-CAM for PyTorch with better visualization"""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.forward_hook = target_layer.register_forward_hook(self.save_activation)
        self.backward_hook = target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_cam(self, input_tensor, class_idx):
        self.model.eval()

        # Forward pass
        output = self.model(input_tensor)

        # Zero gradients
        self.model.zero_grad()

        # Backward pass
        class_score = output[0, class_idx]
        class_score.backward()

        # Get gradients and activations
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]

        # Global average pooling on gradients
        weights = torch.mean(gradients, dim=(1, 2))  # [C]

        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        # Apply ReLU
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam_min = cam.min()
        cam_max = cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        return cam.cpu().numpy()

    def __del__(self):
        self.forward_hook.remove()
        self.backward_hook.remove()


def make_improved_gradcam_tf(model, img_array, pred_index=None):
    """Improved Grad-CAM for TensorFlow with automatic layer detection"""

    # Find the last convolutional layer
    last_conv_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, keras.layers.Conv2D):
            last_conv_layer = layer
            break

    if last_conv_layer is None:
        print("❌ No Conv2D layer found!")
        return None

    print(f"📍 Using layer: {last_conv_layer.name}")

    # Create grad model
    grad_model = keras.models.Model(
        inputs=model.inputs,
        outputs=[last_conv_layer.output, model.output]
    )

    # Compute gradient
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    # Compute gradients
    grads = tape.gradient(class_channel, conv_outputs)

    # Global average pooling on gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight the channels by gradient importance
    conv_outputs = conv_outputs[0]
    pooled_grads = pooled_grads[..., tf.newaxis, tf.newaxis]

    # Create heatmap
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    # Apply ReLU
    heatmap = tf.maximum(heatmap, 0)

    # Normalize
    heatmap_max = tf.reduce_max(heatmap)
    if heatmap_max > 1e-8:
        heatmap = heatmap / heatmap_max

    return heatmap.numpy()


def apply_colormap_and_overlay(heatmap, original_img, alpha=0.4):
    """
    Apply colormap to heatmap and overlay on original image

    Args:
        heatmap: numpy array [H, W] with values in [0, 1]
        original_img: PIL Image or numpy array [H, W, 3]
        alpha: overlay transparency

    Returns:
        overlay: numpy array [H, W, 3] in [0, 1]
    """
    # Ensure original_img is numpy array
    if isinstance(original_img, Image.Image):
        original_img = np.array(original_img)

    # Resize heatmap to match image size
    img_h, img_w = original_img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (img_w, img_h))

    # Convert heatmap to RGB using JET colormap
    heatmap_colored = cv2.applyColorMap(
        np.uint8(255 * heatmap_resized),
        cv2.COLORMAP_JET
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    heatmap_colored = heatmap_colored.astype(np.float32) / 255.0

    # Normalize original image to [0, 1]
    if original_img.max() > 1.0:
        original_img = original_img.astype(np.float32) / 255.0

    # Create overlay
    overlay = (1 - alpha) * original_img + alpha * heatmap_colored
    overlay = np.clip(overlay, 0, 1)

    return heatmap_colored, overlay


def save_gradcam_visualization(original_img, heatmap, pred_class, true_class,
                               save_path, class_names):
    """Save a beautiful Grad-CAM visualization"""

    # Apply colormap and create overlay
    heatmap_colored, overlay = apply_colormap_and_overlay(heatmap, original_img)

    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(original_img)
    axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')

    # Heatmap
    axes[1].imshow(heatmap_colored)
    axes[1].set_title('Grad-CAM Heatmap', fontsize=12, fontweight='bold')
    axes[1].axis('off')

    # Overlay
    axes[2].imshow(overlay)
    is_correct = pred_class == true_class
    color = 'green' if is_correct else 'red'
    title = f'Overlay\n✓ Correct' if is_correct else f'Overlay\n✗ Incorrect'
    axes[2].set_title(title, fontsize=12, fontweight='bold', color=color)
    axes[2].axis('off')

    # Add text box with predictions
    pred_name = class_names[pred_class]
    true_name = class_names[true_class]

    textstr = f'True: {true_name}\nPred: {pred_name}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    fig.text(0.5, 0.02, textstr, fontsize=10, ha='center', bbox=props)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ============================================================================
# CLASS MAPPING VERIFICATION
# ============================================================================

def verify_and_align_class_mappings(pt_map, tf_map):
    """
    Verify class mappings and create conversion if needed

    Returns:
        unified_map: dict mapping class_name -> index
        tf_to_unified: dict to convert TF indices to unified indices (None if aligned)
    """
    print("\n🔍 Verifying class mappings...")

    pt_classes = set(pt_map.keys())
    tf_classes = set(tf_map.keys())

    # Check if class sets match
    if pt_classes != tf_classes:
        print("❌ ERROR: Class sets don't match!")
        print(f"   PyTorch has {len(pt_classes)} classes")
        print(f"   TensorFlow has {len(tf_classes)} classes")
        print(f"   Missing in TF: {pt_classes - tf_classes}")
        print(f"   Missing in PT: {tf_classes - pt_classes}")
        raise ValueError("Class sets must match!")

    print(f"✅ Both models have {len(pt_classes)} classes")

    # Check if indices match
    if pt_map == tf_map:
        print("✅ Class indices are perfectly aligned!")
        return pt_map, None

    print("⚠️  Class indices differ - creating conversion mapping")

    # Use PyTorch mapping as unified
    unified_map = pt_map

    # Create TF to unified conversion
    tf_to_unified = {}
    for class_name in pt_map.keys():
        tf_idx = tf_map[class_name]
        unified_idx = pt_map[class_name]
        tf_to_unified[tf_idx] = unified_idx

    print("✅ Conversion mapping created")
    return unified_map, tf_to_unified


# ============================================================================
# PREPROCESSING VALIDATION
# ============================================================================

def get_preprocessing_transforms(mode, img_size):
    """Get preprocessing based on mode"""
    if mode == 'imagenet':
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
    elif mode == 'simple':
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
    else:
        raise ValueError(f"Unknown preprocessing mode: {mode}")


def preprocess_tf_image(img_path, img_size, mode):
    """Preprocess image for TensorFlow"""
    img = tf.io.read_file(img_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (img_size, img_size))
    img = tf.cast(img, tf.float32)

    if mode == 'simple':
        img = img / 255.0
    elif mode == 'imagenet':
        # ImageNet normalization
        img = img / 255.0
        mean = tf.constant([0.485, 0.456, 0.406])
        std = tf.constant([0.229, 0.224, 0.225])
        img = (img - mean) / std

    return tf.expand_dims(img, 0)


def validate_preprocessing_config():
    """Validate and warn about preprocessing configuration"""
    print("\n⚠️  PREPROCESSING CONFIGURATION CHECK")
    print("=" * 60)
    print(f"PyTorch Mode: {PYTORCH_PREPROCESSING}")
    print(f"TensorFlow Mode: {TENSORFLOW_PREPROCESSING}")

    if PYTORCH_PREPROCESSING != TENSORFLOW_PREPROCESSING:
        print("\n⚠️  WARNING: Models use DIFFERENT preprocessing!")
        print("   This is OK only if they were trained with different preprocessing.")
        print("   Results will reflect real-world performance with these settings.")
    else:
        print("\n✅ Both models use the same preprocessing")

    print("\nIMPORTANT: Ensure these match your training configuration!")
    print("=" * 60)

    response = input("\nProceed? (yes/no): ").strip().lower()
    if response not in ['yes', 'y']:
        print("Aborted by user")
        exit(0)


# ============================================================================
# EVALUATION FUNCTIONS
# ============================================================================

def evaluate_pytorch_model(model, dataloader, device, class_names):
    """Evaluate PyTorch model with proper timing"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_class_names = []
    all_paths = []
    inference_times = []

    # Warmup
    print("  Warming up...")
    with torch.no_grad():
        for i, (images, _, _, _) in enumerate(dataloader):
            if i >= 10:
                break
            _ = model(images.to(device))

    print("  Running inference...")
    with torch.no_grad():
        for images, labels, class_name_batch, paths in tqdm(dataloader, desc="  Progress"):
            images = images.to(device)

            # Synchronize for accurate timing
            if device.type == 'cuda':
                torch.cuda.synchronize()

            start_time = time.perf_counter()
            outputs = model(images)

            if device.type == 'cuda':
                torch.cuda.synchronize()

            inference_times.append(time.perf_counter() - start_time)

            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            all_class_names.extend(class_name_batch)
            all_paths.extend(paths)

    return {
        'predictions': np.array(all_preds),
        'labels': np.array(all_labels),
        'probabilities': np.array(all_probs),
        'class_names': all_class_names,
        'paths': all_paths,
        'inference_times': inference_times
    }


def evaluate_tensorflow_model(model, dataset, class_map, img_size, mode, tf_to_unified=None):
    """Evaluate TensorFlow model with proper timing and index conversion"""
    all_preds = []
    all_labels = []
    all_probs = []
    all_class_names = []
    all_paths = []
    inference_times = []

    # Warmup
    print("  Warming up...")
    warmup_samples = dataset[:min(10, len(dataset))]
    for img_path, _ in warmup_samples:
        img = preprocess_tf_image(img_path, img_size, mode)
        _ = model(img, training=False)

    print("  Running inference...")
    for img_path, class_name in tqdm(dataset, desc="  Progress"):
        try:
            img = preprocess_tf_image(img_path, img_size, mode)

            start_time = time.perf_counter()
            preds = model(img, training=False)
            inference_times.append(time.perf_counter() - start_time)

            pred_idx = int(tf.argmax(preds[0]).numpy())
            probs = tf.nn.softmax(preds[0]).numpy()

            # Convert TF index to unified index if needed
            if tf_to_unified is not None:
                pred_idx = tf_to_unified[pred_idx]

            all_preds.append(pred_idx)
            all_labels.append(class_map[class_name])
            all_probs.append(probs)
            all_class_names.append(class_name)
            all_paths.append(img_path)

        except Exception as e:
            print(f"\n❌ Error processing {img_path}: {e}")
            continue

    return {
        'predictions': np.array(all_preds),
        'labels': np.array(all_labels),
        'probabilities': np.array(all_probs),
        'class_names': all_class_names,
        'paths': all_paths,
        'inference_times': inference_times
    }


# ============================================================================
# METRICS COMPUTATION
# ============================================================================

def compute_metrics(results, class_names):
    """Compute comprehensive metrics"""
    preds = results['predictions']
    labels = results['labels']

    accuracy = accuracy_score(labels, preds)

    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, average=None, zero_division=0
    )

    macro_f1 = np.mean(f1)
    _, _, micro_f1, _ = precision_recall_fscore_support(
        labels, preds, average='micro', zero_division=0
    )

    cm = confusion_matrix(labels, preds)
    cm_normalized = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-10)

    report = classification_report(labels, preds, target_names=class_names,
                                   zero_division=0)

    crop_metrics = compute_per_crop_metrics(results, class_names)

    inf_times = results['inference_times']
    mean_inf_time = np.mean(inf_times) * 1000
    median_inf_time = np.median(inf_times) * 1000
    std_inf_time = np.std(inf_times) * 1000

    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'micro_f1': micro_f1,
        'per_class': {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support
        },
        'confusion_matrix': cm,
        'confusion_matrix_normalized': cm_normalized,
        'classification_report': report,
        'crop_metrics': crop_metrics,
        'mean_inference_time_ms': mean_inf_time,
        'median_inference_time_ms': median_inf_time,
        'std_inference_time_ms': std_inf_time
    }


def compute_per_crop_metrics(results, class_names):
    """Compute accuracy per crop"""
    crop_data = defaultdict(lambda: {'correct': 0, 'total': 0})

    for pred, label, class_name in zip(results['predictions'],
                                       results['labels'],
                                       results['class_names']):
        crop, _ = extract_crop_disease(class_name)
        crop_data[crop]['total'] += 1
        if pred == label:
            crop_data[crop]['correct'] += 1

    crop_metrics = {}
    for crop, data in crop_data.items():
        crop_metrics[crop] = data['correct'] / data['total'] if data['total'] > 0 else 0.0

    return crop_metrics


def compute_agreement_metrics(pt_results, tf_results):
    """Compute agreement between models"""
    pt_preds = pt_results['predictions']
    tf_preds = tf_results['predictions']
    labels = pt_results['labels']

    both_correct = np.sum((pt_preds == labels) & (tf_preds == labels))
    both_wrong = np.sum((pt_preds != labels) & (tf_preds != labels))
    pt_only = np.sum((pt_preds == labels) & (tf_preds != labels))
    tf_only = np.sum((pt_preds != labels) & (tf_preds == labels))

    total = len(labels)

    return {
        'both_correct': both_correct,
        'both_wrong': both_wrong,
        'pytorch_only_correct': pt_only,
        'tensorflow_only_correct': tf_only,
        'agreement_rate': (both_correct + both_wrong) / total,
        'total_samples': total
    }


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_confusion_matrix(cm, class_names, save_path, normalized=False):
    """Plot confusion matrix"""
    fig, ax = plt.subplots(figsize=(20, 18))

    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           ylabel='True Label',
           xlabel='Predicted Label')

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    fmt = '.2f' if normalized else 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=6)

    title = 'Normalized Confusion Matrix' if normalized else 'Confusion Matrix'
    ax.set_title(title, fontsize=16)
    fig.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def generate_gradcam_samples(model, results, dataset, save_dir, class_names,
                             device, framework='pytorch', mode='simple'):
    """Generate Grad-CAM visualizations"""

    correct_indices = np.where(results['predictions'] == results['labels'])[0]
    incorrect_indices = np.where(results['predictions'] != results['labels'])[0]

    num_correct = min(NUM_GRADCAM_CORRECT, len(correct_indices))
    num_incorrect = min(NUM_GRADCAM_INCORRECT, len(incorrect_indices))

    selected_correct = np.random.choice(correct_indices, num_correct, replace=False) if num_correct > 0 else []
    selected_incorrect = np.random.choice(incorrect_indices, num_incorrect, replace=False) if num_incorrect > 0 else []

    all_selected = list(selected_correct) + list(selected_incorrect)

    if framework == 'pytorch':
        # Find target layer
        target_layer = model.layer3[-1].conv2
        gradcam = ImprovedGradCAMPyTorch(model, target_layer)

        for idx in tqdm(all_selected, desc=f"  {framework.upper()} Grad-CAM"):
            img_path = results['paths'][idx]
            pred_idx = results['predictions'][idx]
            true_idx = results['labels'][idx]

            # Load original image
            original_img = Image.open(img_path).convert('RGB')
            original_img_resized = original_img.resize((IMG_SIZE, IMG_SIZE))
            original_array = np.array(original_img_resized)

            # Get preprocessed tensor
            img_tensor = dataset[idx][0].unsqueeze(0).to(device)

            # Generate CAM
            try:
                cam = gradcam.generate_cam(img_tensor, pred_idx)

                # Save visualization
                status = "correct" if pred_idx == true_idx else "incorrect"
                filename = f"{Path(img_path).stem}_{status}_pred{pred_idx}_true{true_idx}.png"
                save_path = save_dir / filename

                save_gradcam_visualization(
                    original_array, cam, pred_idx, true_idx,
                    save_path, class_names
                )
            except Exception as e:
                print(f"\n❌ Failed to generate Grad-CAM for {img_path}: {e}")

    else:  # tensorflow
        for idx in tqdm(all_selected, desc=f"  {framework.upper()} Grad-CAM"):
            img_path = results['paths'][idx]
            pred_idx = results['predictions'][idx]
            true_idx = results['labels'][idx]

            try:
                # Load original image
                original_img = Image.open(img_path).convert('RGB')
                original_img_resized = original_img.resize((IMG_SIZE, IMG_SIZE))
                original_array = np.array(original_img_resized)

                # Preprocess for model
                img_array = preprocess_tf_image(img_path, IMG_SIZE, mode)

                # Generate CAM
                cam = make_improved_gradcam_tf(model, img_array, pred_idx)

                if cam is not None:
                    # Save visualization
                    status = "correct" if pred_idx == true_idx else "incorrect"
                    filename = f"{Path(img_path).stem}_{status}_pred{pred_idx}_true{true_idx}.png"
                    save_path = save_dir / filename

                    save_gradcam_visualization(
                        original_array, cam, pred_idx, true_idx,
                        save_path, class_names
                    )
            except Exception as e:
                print(f"\n❌ Failed to generate Grad-CAM for {img_path}: {e}")

    print(f"  ✅ Generated {len(all_selected)} Grad-CAM visualizations")


# ============================================================================
# RESULTS SAVING
# ============================================================================

def save_metrics_json(metrics, save_path):
    """Save metrics to JSON"""
    json_metrics = {
        'accuracy': float(metrics['accuracy']),
        'macro_f1': float(metrics['macro_f1']),
        'micro_f1': float(metrics['micro_f1']),
        'mean_inference_time_ms': float(metrics['mean_inference_time_ms']),
        'median_inference_time_ms': float(metrics['median_inference_time_ms']),
        'std_inference_time_ms': float(metrics['std_inference_time_ms']),
        'crop_accuracy': {k: float(v) for k, v in metrics['crop_metrics'].items()}
    }

    with open(save_path, 'w') as f:
        json.dump(json_metrics, f, indent=4)


def save_per_class_metrics(metrics, class_names, save_path):
    """Save per-class metrics"""
    df = pd.DataFrame({
        'Class': class_names,
        'Precision': metrics['per_class']['precision'],
        'Recall': metrics['per_class']['recall'],
        'F1-Score': metrics['per_class']['f1'],
        'Support': metrics['per_class']['support']
    })
    df.to_csv(save_path, index=False)


def generate_comparison_report(pt_metrics, tf_metrics, pt_model_size, tf_model_size,
                               pt_params, tf_params, agreement, output_dir):
    """Generate comprehensive comparison report"""

    # Comparison table
    comparison_data = {
        'Metric': [
            'Top-1 Accuracy (%)',
            'Macro F1',
            'Micro F1',
            'Model Size (MB)',
            'Parameters (M)',
            'Mean Inference (ms)',
            'Median Inference (ms)',
        ],
        'PyTorch': [
            f"{pt_metrics['accuracy'] * 100:.2f}",
            f"{pt_metrics['macro_f1']:.4f}",
            f"{pt_metrics['micro_f1']:.4f}",
            f"{pt_model_size:.2f}",
            f"{pt_params / 1e6:.2f}",
            f"{pt_metrics['mean_inference_time_ms']:.2f}",
            f"{pt_metrics['median_inference_time_ms']:.2f}",
        ],
        'TensorFlow': [
            f"{tf_metrics['accuracy'] * 100:.2f}",
            f"{tf_metrics['macro_f1']:.4f}",
            f"{tf_metrics['micro_f1']:.4f}",
            f"{tf_model_size:.2f}",
            f"{tf_params / 1e6:.2f}",
            f"{tf_metrics['mean_inference_time_ms']:.2f}",
            f"{tf_metrics['median_inference_time_ms']:.2f}",
        ]
    }

    df = pd.DataFrame(comparison_data)
    df.to_csv(output_dir / 'comparison_table.csv', index=False)

    # Detailed summary
    summary = f"""
{'=' * 80}
MODEL COMPARISON SUMMARY
{'=' * 80}

OVERALL PERFORMANCE:
--------------------
PyTorch Accuracy:    {pt_metrics['accuracy'] * 100:.2f}%
TensorFlow Accuracy: {tf_metrics['accuracy'] * 100:.2f}%
Accuracy Difference: {abs(pt_metrics['accuracy'] - tf_metrics['accuracy']) * 100:.2f}%

F1 SCORES:
----------
PyTorch Macro F1:    {pt_metrics['macro_f1']:.4f}
TensorFlow Macro F1: {tf_metrics['macro_f1']:.4f}

PyTorch Micro F1:    {pt_metrics['micro_f1']:.4f}
TensorFlow Micro F1: {tf_metrics['micro_f1']:.4f}

MODEL EFFICIENCY:
-----------------
PyTorch Size:        {pt_model_size:.2f} MB ({pt_params / 1e6:.2f}M params)
TensorFlow Size:     {tf_model_size:.2f} MB ({tf_params / 1e6:.2f}M params)

INFERENCE SPEED:
----------------
PyTorch Mean:        {pt_metrics['mean_inference_time_ms']:.2f} ms
PyTorch Median:      {pt_metrics['median_inference_time_ms']:.2f} ms
TensorFlow Mean:     {tf_metrics['mean_inference_time_ms']:.2f} ms
TensorFlow Median:   {tf_metrics['median_inference_time_ms']:.2f} ms

MODEL AGREEMENT:
----------------
Both Correct:        {agreement['both_correct']} ({agreement['both_correct'] / agreement['total_samples'] * 100:.1f}%)
Both Wrong:          {agreement['both_wrong']} ({agreement['both_wrong'] / agreement['total_samples'] * 100:.1f}%)
PyTorch Only:        {agreement['pytorch_only_correct']} ({agreement['pytorch_only_correct'] / agreement['total_samples'] * 100:.1f}%)
TensorFlow Only:     {agreement['tensorflow_only_correct']} ({agreement['tensorflow_only_correct'] / agreement['total_samples'] * 100:.1f}%)
Agreement Rate:      {agreement['agreement_rate'] * 100:.2f}%

PER-CROP ACCURACY (PyTorch):
----------------------------
"""

    for crop, acc in sorted(pt_metrics['crop_metrics'].items(), key=lambda x: x[1], reverse=True):
        summary += f"  {crop:20s}: {acc * 100:6.2f}%\n"

    summary += "\nPER-CROP ACCURACY (TensorFlow):\n"
    summary += "-------------------------------\n"

    for crop, acc in sorted(tf_metrics['crop_metrics'].items(), key=lambda x: x[1], reverse=True):
        summary += f"  {crop:20s}: {acc * 100:6.2f}%\n"

    summary += f"\n{'=' * 80}\n"
    summary += "WINNER BY METRIC:\n"
    summary += f"{'=' * 80}\n"
    summary += f"Accuracy:  {'PyTorch' if pt_metrics['accuracy'] > tf_metrics['accuracy'] else 'TensorFlow'}\n"
    summary += f"Speed:     {'PyTorch' if pt_metrics['median_inference_time_ms'] < tf_metrics['median_inference_time_ms'] else 'TensorFlow'}\n"
    summary += f"Size:      {'PyTorch' if pt_model_size < tf_model_size else 'TensorFlow'}\n"
    summary += f"{'=' * 80}\n"

    with open(output_dir / 'summary.txt', 'w') as f:
        f.write(summary)

    print(summary)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution"""
    print("=" * 80)
    print("PERFECT MODEL COMPARISON SCRIPT")
    print("PyTorch vs TensorFlow - Comprehensive Evaluation")
    print("=" * 80)

    # Validate paths
    print("\n🔍 Validating paths...")
    for path, name in [
        (PYTORCH_MODEL_PATH, "PyTorch model"),
        (TENSORFLOW_MODEL_PATH, "TensorFlow model"),
        (PYTORCH_CLASS_MAP, "PyTorch class map"),
        (TENSORFLOW_CLASS_MAP, "TensorFlow class map"),
        (TEST_DATASET_DIR, "Test dataset")
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name} not found: {path}")
    print("✅ All paths validated!")

    # Create output directories
    output_dir = Path(OUTPUT_DIR)
    pt_dir = output_dir / 'pytorch'
    tf_dir = output_dir / 'tensorflow'
    comp_dir = output_dir / 'comparison'
    pt_gradcam_dir = pt_dir / 'gradcam'
    tf_gradcam_dir = tf_dir / 'gradcam'

    for d in [pt_dir, tf_dir, comp_dir, pt_gradcam_dir, tf_gradcam_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"✅ Output directory: {output_dir}")

    # Load and verify class mappings
    with open(PYTORCH_CLASS_MAP, 'r') as f:
        pt_class_map = json.load(f)
    with open(TENSORFLOW_CLASS_MAP, 'r') as f:
        tf_class_map = json.load(f)

    unified_map, tf_to_unified = verify_and_align_class_mappings(pt_class_map, tf_class_map)
    class_names = sorted(unified_map.keys(), key=lambda x: unified_map[x])
    num_classes = len(class_names)

    print(f"\n📊 Dataset Info:")
    print(f"   Classes: {num_classes}")
    print(f"   Sample: {', '.join(class_names[:3])}...")

    # Validate preprocessing
    validate_preprocessing_config()

    # ========================================================================
    # PYTORCH EVALUATION
    # ========================================================================
    print("\n" + "=" * 80)
    print("EVALUATING PYTORCH MODEL")
    print("=" * 80)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}")

    print("\n📥 Loading PyTorch model...")
    pt_model = SEResNetLite(num_classes=num_classes).to(device)
    state_dict = torch.load(PYTORCH_MODEL_PATH, map_location=device)
    pt_model.load_state_dict(state_dict)
    pt_model.eval()

    pt_model_size = os.path.getsize(PYTORCH_MODEL_PATH) / (1024 * 1024)
    pt_params = sum(p.numel() for p in pt_model.parameters() if p.requires_grad)

    print(f"✅ Loaded: {pt_model_size:.2f} MB, {pt_params / 1e6:.2f}M params")

    # Prepare dataset
    print("\n📁 Preparing PyTorch dataset...")
    pt_transform = get_preprocessing_transforms(PYTORCH_PREPROCESSING, IMG_SIZE)
    pt_dataset = TestDataset(TEST_DATASET_DIR, transform=pt_transform)
    pt_loader = DataLoader(pt_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    print(f"✅ {len(pt_dataset)} test samples")

    # Evaluate
    print("\n🚀 Evaluating PyTorch model...")
    pt_results = evaluate_pytorch_model(pt_model, pt_loader, device, class_names)
    pt_metrics = compute_metrics(pt_results, class_names)

    print(f"\n✨ PyTorch Results:")
    print(f"   Accuracy:  {pt_metrics['accuracy'] * 100:.2f}%")
    print(f"   Macro F1:  {pt_metrics['macro_f1']:.4f}")
    print(f"   Inference: {pt_metrics['median_inference_time_ms']:.2f} ms (median)")

    # Save results
    print("\n💾 Saving PyTorch results...")
    save_metrics_json(pt_metrics, pt_dir / 'metrics.json')
    save_per_class_metrics(pt_metrics, class_names, pt_dir / 'per_class_metrics.csv')

    with open(pt_dir / 'classification_report.txt', 'w') as f:
        f.write(pt_metrics['classification_report'])

    plot_confusion_matrix(pt_metrics['confusion_matrix'], class_names,
                          pt_dir / 'confusion_matrix.png', normalized=False)
    plot_confusion_matrix(pt_metrics['confusion_matrix_normalized'], class_names,
                          pt_dir / 'confusion_matrix_normalized.png', normalized=True)

    # Generate Grad-CAMs
    print("\n🔥 Generating PyTorch Grad-CAM...")
    generate_gradcam_samples(pt_model, pt_results, pt_dataset, pt_gradcam_dir,
                             class_names, device, 'pytorch', PYTORCH_PREPROCESSING)

    # ========================================================================
    # TENSORFLOW EVALUATION
    # ========================================================================
    print("\n" + "=" * 80)
    print("EVALUATING TENSORFLOW MODEL")
    print("=" * 80)

    print("\n📥 Loading TensorFlow model...")
    tf_model = keras.models.load_model(TENSORFLOW_MODEL_PATH)

    tf_model_size = os.path.getsize(TENSORFLOW_MODEL_PATH) / (1024 * 1024)
    tf_params = tf_model.count_params()

    print(f"✅ Loaded: {tf_model_size:.2f} MB, {tf_params / 1e6:.2f}M params")

    # Prepare dataset
    print("\n📁 Preparing TensorFlow dataset...")
    tf_samples = []
    for class_folder in sorted(Path(TEST_DATASET_DIR).iterdir()):
        if class_folder.is_dir():
            for img_path in class_folder.glob('*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    tf_samples.append((str(img_path), class_folder.name))
    print(f"✅ {len(tf_samples)} test samples")

    # Evaluate
    print("\n🚀 Evaluating TensorFlow model...")
    tf_results = evaluate_tensorflow_model(tf_model, tf_samples, unified_map,
                                           IMG_SIZE, TENSORFLOW_PREPROCESSING, tf_to_unified)
    tf_metrics = compute_metrics(tf_results, class_names)

    print(f"\n✨ TensorFlow Results:")
    print(f"   Accuracy:  {tf_metrics['accuracy'] * 100:.2f}%")
    print(f"   Macro F1:  {tf_metrics['macro_f1']:.4f}")
    print(f"   Inference: {tf_metrics['median_inference_time_ms']:.2f} ms (median)")

    # Save results
    print("\n💾 Saving TensorFlow results...")
    save_metrics_json(tf_metrics, tf_dir / 'metrics.json')
    save_per_class_metrics(tf_metrics, class_names, tf_dir / 'per_class_metrics.csv')

    with open(tf_dir / 'classification_report.txt', 'w') as f:
        f.write(tf_metrics['classification_report'])

    plot_confusion_matrix(tf_metrics['confusion_matrix'], class_names,
                          tf_dir / 'confusion_matrix.png', normalized=False)
    plot_confusion_matrix(tf_metrics['confusion_matrix_normalized'], class_names,
                          tf_dir / 'confusion_matrix_normalized.png', normalized=True)

    # Generate Grad-CAMs
    print("\n🔥 Generating TensorFlow Grad-CAM...")
    generate_gradcam_samples(tf_model, tf_results, None, tf_gradcam_dir,
                             class_names, None, 'tensorflow', TENSORFLOW_PREPROCESSING)

    # ========================================================================
    # COMPARISON
    # ========================================================================
    print("\n" + "=" * 80)
    print("GENERATING COMPARISON REPORT")
    print("=" * 80)

    agreement = compute_agreement_metrics(pt_results, tf_results)

    generate_comparison_report(pt_metrics, tf_metrics, pt_model_size, tf_model_size,
                               pt_params, tf_params, agreement, comp_dir)

    # Crop comparison chart
    print("\n📊 Creating comparison visualizations...")
    crops = sorted(set(pt_metrics['crop_metrics'].keys()) | set(tf_metrics['crop_metrics'].keys()))
    pt_crop_accs = [pt_metrics['crop_metrics'].get(crop, 0) * 100 for crop in crops]
    tf_crop_accs = [tf_metrics['crop_metrics'].get(crop, 0) * 100 for crop in crops]

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(crops))
    width = 0.35

    ax.bar(x - width / 2, pt_crop_accs, width, label='PyTorch', alpha=0.8, color='#1f77b4')
    ax.bar(x + width / 2, tf_crop_accs, width, label='TensorFlow', alpha=0.8, color='#ff7f0e')

    ax.set_xlabel('Crop Type', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Per-Crop Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(crops, rotation=45, ha='right')
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(comp_dir / 'crop_accuracy_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n" + "=" * 80)
    print("✅ EVALUATION COMPLETE!")
    print("=" * 80)
    print(f"\n📂 Results saved to: {output_dir}")
    print(f"   • PyTorch results: {pt_dir}")
    print(f"   • TensorFlow results: {tf_dir}")
    print(f"   • Comparison: {comp_dir}")
    print("\n🎉 All done! Check the results for detailed analysis.")


if __name__ == "__main__":
    main()