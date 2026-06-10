"""
Unified Evaluation Script for PyTorch and TensorFlow Crop Disease Classification Models
Generates comprehensive metrics, Grad-CAM visualizations, and comparison reports.

FIXED VERSION - Resolves SE Block naming mismatch and ensures proper evaluation

USAGE: Simply configure the variables below and run: python compare.py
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

# PyTorch imports
import torch
import torch.nn as nn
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
PYTORCH_MODEL_PATH = 'best_se_resnet_pytorch_mapped.pth'  # Path to your PyTorch .pth file
PYTORCH_CLASS_MAP = 'pytorch_class_indices.json'  # Path to PyTorch class mapping JSON

# TensorFlow Model Configuration
TENSORFLOW_MODEL_PATH = 'se_resnet_lite_wjson.keras'  # Path to your TensorFlow .keras or .h5 file
TENSORFLOW_CLASS_MAP = 'tf_class_indices.json'  # Path to TensorFlow class mapping JSON

# Dataset Configuration
TEST_DATASET_DIR = 'test_all'  # Path to test dataset folder

# Output Configuration
OUTPUT_DIR = 'Compare_results'  # Where to save all results

# Model Configuration
IMG_SIZE = 128  # Image size (should match training)
BATCH_SIZE = 16  # Batch size for evaluation

# ============================================================================
# END OF CONFIGURATION
# ============================================================================


# ============================================================================
# SECTION 1: DATASET HANDLING
# ============================================================================

class TestDataset(Dataset):
    """Custom PyTorch dataset for test images"""

    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []
        self.class_to_idx = {}
        self.classes = []

        # Gather all image paths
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


def load_test_images_tf(test_dir, img_size):
    """Load test images for TensorFlow model"""
    samples = []
    class_folders = sorted([d for d in Path(test_dir).iterdir() if d.is_dir()])

    for class_folder in class_folders:
        class_name = class_folder.name
        for img_path in class_folder.glob('*'):
            if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                samples.append((str(img_path), class_name))

    return samples


def extract_crop_disease(class_name):
    """Extract crop and disease from class name (format: crop_disease)"""
    parts = class_name.split('_', 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return parts[0], 'unknown'


# ============================================================================
# SECTION 2: PYTORCH MODEL LOADING & GRAD-CAM (FIXED)
# ============================================================================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block - FIXED to match training script"""

    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        # FIXED: Changed from 'squeeze' to 'avg_pool'
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # FIXED: Changed from 'excitation' to 'fc'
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
    """Residual Block with SE module - FIXED"""

    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()

        # Main Path
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # SE Attention
        self.se = SEBlock(out_channels)

        # Shortcut Path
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

        # Apply SE Block
        out = self.se(out)

        # Add Shortcut
        out += self.shortcut(x)
        out = torch.relu(out)
        return out


class SEResNetLite(nn.Module):
    """SE-ResNet Lite Architecture - FIXED"""

    def __init__(self, num_classes):
        super(SEResNetLite, self).__init__()

        # Stem
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Layers
        self.layer1 = self._make_layer(64, 64, blocks=2, stride=1)
        self.layer2 = self._make_layer(64, 128, blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, blocks=2, stride=2)

        # Head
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


class GradCAMPyTorch:
    """Grad-CAM implementation for PyTorch"""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_cam(self, input_tensor, class_idx):
        self.model.eval()
        output = self.model(input_tensor)

        self.model.zero_grad()
        class_score = output[0, class_idx]
        class_score.backward()

        gradients = self.gradients[0]
        activations = self.activations[0]

        weights = torch.mean(gradients, dim=(1, 2))
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)

        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = torch.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.cpu().numpy()


# ============================================================================
# SECTION 3: TENSORFLOW GRAD-CAM
# ============================================================================

def make_gradcam_heatmap_tf(model, img_array, last_conv_layer_name, pred_index=None):
    """Generate Grad-CAM heatmap for TensorFlow model"""
    try:
        grad_model = keras.models.Model(
            [model.inputs],
            [model.get_layer(last_conv_layer_name).output, model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            if pred_index is None:
                pred_index = tf.argmax(predictions[0])
            class_channel = predictions[:, pred_index]

        grads = tape.gradient(class_channel, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

        return heatmap.numpy()
    except Exception as e:
        print(f"Warning: Could not generate Grad-CAM: {e}")
        return None


def find_last_conv_layer_tf(model):
    """Find the last convolutional layer in TensorFlow model"""
    for layer in reversed(model.layers):
        if isinstance(layer, keras.layers.Conv2D):
            return layer.name
    return None


# ============================================================================
# SECTION 4: EVALUATION FUNCTIONS
# ============================================================================

def evaluate_pytorch_model(model, dataloader, device, class_names):
    """Evaluate PyTorch model and return predictions"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_class_names = []
    all_paths = []
    inference_times = []

    with torch.no_grad():
        for images, labels, class_name_batch, paths in tqdm(dataloader, desc="PyTorch Inference"):
            images = images.to(device)

            start_time = time.time()
            outputs = model(images)
            inference_times.append(time.time() - start_time)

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


def evaluate_tensorflow_model(model, samples, class_map, img_size):
    """Evaluate TensorFlow model and return predictions"""
    all_preds = []
    all_labels = []
    all_probs = []
    all_class_names = []
    all_paths = []
    inference_times = []

    for img_path, class_name in tqdm(samples, desc="TensorFlow Inference"):
        try:
            # Load and preprocess
            img = tf.io.read_file(img_path)
            img = tf.image.decode_jpeg(img, channels=3)
            img = tf.image.resize(img, (img_size, img_size))
            img = tf.cast(img, tf.float32) / 255.0
            img = tf.expand_dims(img, 0)

            # Inference
            start_time = time.time()
            preds = model(img, training=False)
            inference_times.append(time.time() - start_time)

            pred_idx = tf.argmax(preds[0]).numpy()
            probs = tf.nn.softmax(preds[0]).numpy()

            all_preds.append(pred_idx)
            all_labels.append(class_map[class_name])
            all_probs.append(probs)
            all_class_names.append(class_name)
            all_paths.append(img_path)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

    return {
        'predictions': np.array(all_preds),
        'labels': np.array(all_labels),
        'probabilities': np.array(all_probs),
        'class_names': all_class_names,
        'paths': all_paths,
        'inference_times': inference_times
    }


def compute_metrics(results, class_names):
    """Compute comprehensive classification metrics"""
    preds = results['predictions']
    labels = results['labels']

    # Overall accuracy
    accuracy = accuracy_score(labels, preds)

    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, average=None, zero_division=0
    )

    # Macro and Micro F1
    macro_f1 = np.mean(f1)
    _, _, micro_f1, _ = precision_recall_fscore_support(
        labels, preds, average='micro', zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(labels, preds)
    cm_normalized = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-10)

    # Classification report
    report = classification_report(labels, preds, target_names=class_names, zero_division=0)

    # Per-crop metrics
    crop_metrics = compute_per_crop_metrics(results, class_names)

    # Inference time statistics
    inf_times = results['inference_times']
    mean_inf_time = np.mean(inf_times) * 1000  # Convert to ms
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


def get_model_size(model_path):
    """Get model file size in MB"""
    return os.path.getsize(model_path) / (1024 * 1024)


def count_parameters_pytorch(model):
    """Count trainable parameters in PyTorch model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_parameters_tensorflow(model):
    """Count trainable parameters in TensorFlow model"""
    return model.count_params()


# ============================================================================
# SECTION 5: VISUALIZATION FUNCTIONS
# ============================================================================

def plot_confusion_matrix(cm, class_names, save_path, normalized=False):
    """Plot and save confusion matrix"""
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

    # Add values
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


def save_gradcam_pytorch(model, image_tensor, img_path, pred_idx, true_idx,
                         save_dir, class_names, device):
    """Generate and save Grad-CAM for PyTorch model"""
    try:
        # Find last conv layer in layer3
        target_layer = model.layer3[-1].conv2

        gradcam = GradCAMPyTorch(model, target_layer)
        cam = gradcam.generate_cam(image_tensor.unsqueeze(0).to(device), pred_idx)

        # Load original image
        original_img = Image.open(img_path).convert('RGB')
        original_img = original_img.resize((128, 128))
        original_array = np.array(original_img) / 255.0

        # Resize CAM
        cam_resized = np.array(Image.fromarray(cam).resize((128, 128), Image.BILINEAR))

        # Create heatmap
        heatmap = plt.cm.jet(cam_resized)[:, :, :3]

        # Overlay
        overlay = 0.6 * original_array + 0.4 * heatmap
        overlay = np.clip(overlay, 0, 1)

        # Plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(original_array)
        axes[0].set_title('Original')
        axes[0].axis('off')

        axes[1].imshow(heatmap)
        axes[1].set_title('Grad-CAM')
        axes[1].axis('off')

        axes[2].imshow(overlay)
        axes[2].set_title(f'Overlay\nTrue: {class_names[true_idx]}\nPred: {class_names[pred_idx]}')
        axes[2].axis('off')

        plt.tight_layout()
        filename = f"{Path(img_path).stem}_pred{pred_idx}_true{true_idx}.png"
        plt.savefig(save_dir / filename, dpi=100, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"Warning: Could not generate PyTorch Grad-CAM for {img_path}: {e}")


def save_gradcam_tensorflow(model, img_path, pred_idx, true_idx,
                            save_dir, class_names, img_size):
    """Generate and save Grad-CAM for TensorFlow model"""
    try:
        # Find last conv layer
        last_conv_layer = find_last_conv_layer_tf(model)

        if last_conv_layer is None:
            print("Warning: No convolutional layer found in TensorFlow model")
            return

        # Load and preprocess
        img = tf.io.read_file(img_path)
        img = tf.image.decode_jpeg(img, channels=3)
        img_resized = tf.image.resize(img, (img_size, img_size))
        img_array = tf.cast(img_resized, tf.float32) / 255.0
        img_array = tf.expand_dims(img_array, 0)

        # Generate CAM
        heatmap = make_gradcam_heatmap_tf(model, img_array, last_conv_layer, pred_idx)

        if heatmap is None:
            return

        # Original image
        original_array = img_resized.numpy().astype(np.uint8)

        # Resize heatmap
        heatmap_resized = np.array(Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
            (img_size, img_size), Image.BILINEAR)) / 255.0

        # Create heatmap
        heatmap_colored = plt.cm.jet(heatmap_resized)[:, :, :3]

        # Overlay
        overlay = 0.6 * (original_array / 255.0) + 0.4 * heatmap_colored
        overlay = np.clip(overlay, 0, 1)

        # Plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(original_array)
        axes[0].set_title('Original')
        axes[0].axis('off')

        axes[1].imshow(heatmap_colored)
        axes[1].set_title('Grad-CAM')
        axes[1].axis('off')

        axes[2].imshow(overlay)
        axes[2].set_title(f'Overlay\nTrue: {class_names[true_idx]}\nPred: {class_names[pred_idx]}')
        axes[2].axis('off')

        plt.tight_layout()
        filename = f"{Path(img_path).stem}_pred{pred_idx}_true{true_idx}.png"
        plt.savefig(save_dir / filename, dpi=100, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"Warning: Could not generate TensorFlow Grad-CAM for {img_path}: {e}")


# ============================================================================
# SECTION 6: RESULTS SAVING
# ============================================================================

def save_metrics_json(metrics, save_path):
    """Save metrics to JSON file"""
    # Convert numpy types to Python types
    json_metrics = {
        'accuracy': float(metrics['accuracy']),
        'macro_f1': float(metrics['macro_f1']),
        'micro_f1': float(metrics['micro_f1']),
        'mean_inference_time_ms': float(metrics['mean_inference_time_ms']),
        'std_inference_time_ms': float(metrics['std_inference_time_ms']),
        'crop_accuracy': {k: float(v) for k, v in metrics['crop_metrics'].items()}
    }

    with open(save_path, 'w') as f:
        json.dump(json_metrics, f, indent=4)


def save_per_class_metrics(metrics, class_names, save_path):
    """Save per-class metrics to CSV"""
    df = pd.DataFrame({
        'Class': class_names,
        'Precision': metrics['per_class']['precision'],
        'Recall': metrics['per_class']['recall'],
        'F1-Score': metrics['per_class']['f1'],
        'Support': metrics['per_class']['support']
    })
    df.to_csv(save_path, index=False)


def save_per_crop_metrics(metrics, save_path):
    """Save per-crop metrics to CSV"""
    df = pd.DataFrame([
        {'Crop': crop, 'Accuracy': acc}
        for crop, acc in metrics['crop_metrics'].items()
    ])
    df = df.sort_values('Accuracy', ascending=False)
    df.to_csv(save_path, index=False)


def generate_comparison_report(pt_metrics, tf_metrics, pt_model_size, tf_model_size,
                               pt_params, tf_params, output_dir):
    """Generate comparison table and summary"""
    # Comparison table
    comparison_data = {
        'Metric': [
            'Top-1 Accuracy (%)',
            'Macro F1',
            'Micro F1',
            'Model Size (MB)',
            'Parameters (M)',
            'Inference Time (ms)',
        ],
        'PyTorch': [
            f"{pt_metrics['accuracy'] * 100:.2f}",
            f"{pt_metrics['macro_f1']:.4f}",
            f"{pt_metrics['micro_f1']:.4f}",
            f"{pt_model_size:.2f}",
            f"{pt_params / 1e6:.2f}",
            f"{pt_metrics['mean_inference_time_ms']:.2f} ± {pt_metrics['std_inference_time_ms']:.2f}",
        ],
        'TensorFlow': [
            f"{tf_metrics['accuracy'] * 100:.2f}",
            f"{tf_metrics['macro_f1']:.4f}",
            f"{tf_metrics['micro_f1']:.4f}",
            f"{tf_model_size:.2f}",
            f"{tf_params / 1e6:.2f}",
            f"{tf_metrics['mean_inference_time_ms']:.2f} ± {tf_metrics['std_inference_time_ms']:.2f}",
        ]
    }

    # Determine winner for each metric
    winners = []
    for i, metric in enumerate(comparison_data['Metric']):
        pt_val = float(comparison_data['PyTorch'][i].split('±')[0].strip())
        tf_val = float(comparison_data['TensorFlow'][i].split('±')[0].strip())

        if 'Size' in metric:
            winners.append('TensorFlow' if tf_val < pt_val else 'PyTorch')
        else:
            winners.append('PyTorch' if pt_val > tf_val else 'TensorFlow')

    comparison_data['Winner'] = winners

    df = pd.DataFrame(comparison_data)
    df.to_csv(output_dir / 'comparison_table.csv', index=False)

    # Summary text
    summary = f"""
MODEL COMPARISON SUMMARY
========================

Overall Performance:
--------------------
PyTorch Accuracy: {pt_metrics['accuracy'] * 100:.2f}%
TensorFlow Accuracy: {tf_metrics['accuracy'] * 100:.2f}%
Difference: {abs(pt_metrics['accuracy'] - tf_metrics['accuracy']) * 100:.2f}%

F1 Scores:
----------
PyTorch Macro F1: {pt_metrics['macro_f1']:.4f}
TensorFlow Macro F1: {tf_metrics['macro_f1']:.4f}

Model Efficiency:
-----------------
PyTorch Size: {pt_model_size:.2f} MB
TensorFlow Size: {tf_model_size:.2f} MB

PyTorch Parameters: {pt_params / 1e6:.2f}M
TensorFlow Parameters: {tf_params / 1e6:.2f}M

Inference Speed:
----------------
PyTorch: {pt_metrics['mean_inference_time_ms']:.2f} ± {pt_metrics['std_inference_time_ms']:.2f} ms
TensorFlow: {tf_metrics['mean_inference_time_ms']:.2f} ± {tf_metrics['std_inference_time_ms']:.2f} ms

Per-Crop Performance (PyTorch):
-------------------------------
"""
    for crop, acc in sorted(pt_metrics['crop_metrics'].items(), key=lambda x: x[1], reverse=True):
        summary += f"{crop}: {acc * 100:.2f}%\n"

    summary += "\nPer-Crop Performance (TensorFlow):\n"
    summary += "-----------------------------------\n"
    for crop, acc in sorted(tf_metrics['crop_metrics'].items(), key=lambda x: x[1], reverse=True):
        summary += f"{crop}: {acc * 100:.2f}%\n"

    with open(output_dir / 'summary.txt', 'w') as f:
        f.write(summary)

    print(summary)


# ============================================================================
# SECTION 7: MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    print("=" * 80)
    print("UNIFIED MODEL EVALUATION & COMPARISON - FIXED VERSION")
    print("=" * 80)
    print("\n📋 Configuration:")
    print(f"  PyTorch Model: {PYTORCH_MODEL_PATH}")
    print(f"  TensorFlow Model: {TENSORFLOW_MODEL_PATH}")
    print(f"  Test Dataset: {TEST_DATASET_DIR}")
    print(f"  Output Directory: {OUTPUT_DIR}")
    print(f"  Image Size: {IMG_SIZE}x{IMG_SIZE}")
    print(f"  Batch Size: {BATCH_SIZE}")

    # Validate paths
    print("\n🔍 Validating paths...")
    if not os.path.exists(PYTORCH_MODEL_PATH):
        raise FileNotFoundError(f"PyTorch model not found: {PYTORCH_MODEL_PATH}")
    if not os.path.exists(TENSORFLOW_MODEL_PATH):
        raise FileNotFoundError(f"TensorFlow model not found: {TENSORFLOW_MODEL_PATH}")
    if not os.path.exists(PYTORCH_CLASS_MAP):
        raise FileNotFoundError(f"PyTorch class map not found: {PYTORCH_CLASS_MAP}")
    if not os.path.exists(TENSORFLOW_CLASS_MAP):
        raise FileNotFoundError(f"TensorFlow class map not found: {TENSORFLOW_CLASS_MAP}")
    if not os.path.exists(TEST_DATASET_DIR):
        raise FileNotFoundError(f"Test dataset not found: {TEST_DATASET_DIR}")
    print("✅ All paths validated successfully!")

    # Create output directories
    output_dir = Path(OUTPUT_DIR)
    pt_dir = output_dir / 'pytorch'
    tf_dir = output_dir / 'tensorflow'
    comp_dir = output_dir / 'comparison'
    pt_gradcam_dir = pt_dir / 'gradcam'
    tf_gradcam_dir = tf_dir / 'gradcam'

    for d in [pt_dir, tf_dir, comp_dir, pt_gradcam_dir, tf_gradcam_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"✅ Output directories created at: {output_dir}")

    # Load class mapping (use PyTorch mapping as primary)
    print("\n📂 Loading class mapping...")
    with open(PYTORCH_CLASS_MAP, 'r') as f:
        class_map = json.load(f)

    class_names = sorted(class_map.keys(), key=lambda x: class_map[x])
    num_classes = len(class_names)
    print(f"✅ Number of classes: {num_classes}")
    print(f"   Sample classes: {', '.join(class_names[:5])}...")

    # ========================================================================
    # PYTORCH EVALUATION
    # ========================================================================
    print("\n" + "=" * 80)
    print("EVALUATING PYTORCH MODEL")
    print("=" * 80)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}")

    # Load PyTorch model
    print("\n📥 Loading PyTorch model...")
    pt_model = SEResNetLite(num_classes=num_classes).to(device)

    try:
        state_dict = torch.load(PYTORCH_MODEL_PATH, map_location=device)
        pt_model.load_state_dict(state_dict)
        print("✅ PyTorch model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading PyTorch model: {e}")
        raise

    pt_model.eval()

    pt_model_size = get_model_size(PYTORCH_MODEL_PATH)
    pt_params = count_parameters_pytorch(pt_model)
    print(f"📊 Model size: {pt_model_size:.2f} MB")
    print(f"🔢 Parameters: {pt_params / 1e6:.2f}M")

    # Prepare PyTorch dataset
    print("\n📄 Preparing PyTorch test dataset...")
    pt_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    pt_dataset = TestDataset(TEST_DATASET_DIR, transform=pt_transform)
    pt_loader = DataLoader(pt_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    print(f"✅ Test samples: {len(pt_dataset)}")

    # Evaluate
    print("\n🚀 Running PyTorch inference...")
    pt_results = evaluate_pytorch_model(pt_model, pt_loader, device, class_names)

    # Compute metrics
    print("📊 Computing PyTorch metrics...")
    pt_metrics = compute_metrics(pt_results, class_names)

    print(f"\n✨ PyTorch Results:")
    print(f"  🎯 Accuracy: {pt_metrics['accuracy'] * 100:.2f}%")
    print(f"  📈 Macro F1: {pt_metrics['macro_f1']:.4f}")
    print(f"  📈 Micro F1: {pt_metrics['micro_f1']:.4f}")
    print(f"  ⚡ Inference: {pt_metrics['mean_inference_time_ms']:.2f} ± {pt_metrics['std_inference_time_ms']:.2f} ms")

    # Save PyTorch results
    print("\n💾 Saving PyTorch results...")
    save_metrics_json(pt_metrics, pt_dir / 'metrics.json')
    save_per_class_metrics(pt_metrics, class_names, pt_dir / 'per_class_metrics.csv')
    save_per_crop_metrics(pt_metrics, pt_dir / 'per_crop_metrics.csv')

    # Save classification report
    with open(pt_dir / 'classification_report.txt', 'w') as f:
        f.write("PyTorch Classification Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(pt_metrics['classification_report'])

    plot_confusion_matrix(pt_metrics['confusion_matrix'], class_names,
                          pt_dir / 'confusion_matrix_raw.png', normalized=False)
    plot_confusion_matrix(pt_metrics['confusion_matrix_normalized'], class_names,
                          pt_dir / 'confusion_matrix_normalized.png', normalized=True)
    print("✅ PyTorch results saved!")

    # Generate PyTorch Grad-CAMs
    print("\n🔥 Generating PyTorch Grad-CAM visualizations...")

    # Find correctly classified samples
    correct_indices = np.where(pt_results['predictions'] == pt_results['labels'])[0]
    incorrect_indices = np.where(pt_results['predictions'] != pt_results['labels'])[0]

    # Sample 5 correct and 5 incorrect
    num_correct = min(5, len(correct_indices))
    num_incorrect = min(5, len(incorrect_indices))

    if num_correct > 0:
        selected_correct = np.random.choice(correct_indices, num_correct, replace=False)
        for idx in tqdm(selected_correct, desc="PyTorch Grad-CAM (Correct)"):
            img_tensor = pt_dataset[idx][0]
            img_path = pt_results['paths'][idx]
            pred_idx = pt_results['predictions'][idx]
            true_idx = pt_results['labels'][idx]

            save_gradcam_pytorch(pt_model, img_tensor, img_path, pred_idx, true_idx,
                                 pt_gradcam_dir, class_names, device)

    if num_incorrect > 0:
        selected_incorrect = np.random.choice(incorrect_indices, num_incorrect, replace=False)
        for idx in tqdm(selected_incorrect, desc="PyTorch Grad-CAM (Incorrect)"):
            img_tensor = pt_dataset[idx][0]
            img_path = pt_results['paths'][idx]
            pred_idx = pt_results['predictions'][idx]
            true_idx = pt_results['labels'][idx]

            save_gradcam_pytorch(pt_model, img_tensor, img_path, pred_idx, true_idx,
                                 pt_gradcam_dir, class_names, device)

    print(f"✅ Generated {num_correct + num_incorrect} PyTorch Grad-CAM visualizations")

    # ========================================================================
    # TENSORFLOW EVALUATION
    # ========================================================================
    print("\n" + "=" * 80)
    print("EVALUATING TENSORFLOW MODEL")
    print("=" * 80)

    # Load TensorFlow model
    print("\n📥 Loading TensorFlow model...")
    try:
        tf_model = keras.models.load_model(TENSORFLOW_MODEL_PATH)
        print("✅ TensorFlow model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading TensorFlow model: {e}")
        raise

    tf_model_size = get_model_size(TENSORFLOW_MODEL_PATH)
    tf_params = count_parameters_tensorflow(tf_model)
    print(f"📊 Model size: {tf_model_size:.2f} MB")
    print(f"🔢 Parameters: {tf_params / 1e6:.2f}M")

    # Load TensorFlow class mapping
    print("\n📂 Loading TensorFlow class mapping...")
    with open(TENSORFLOW_CLASS_MAP, 'r') as f:
        tf_class_map = json.load(f)

    # Prepare TensorFlow dataset
    print("\n📄 Preparing TensorFlow test dataset...")
    tf_samples = load_test_images_tf(TEST_DATASET_DIR, IMG_SIZE)
    print(f"✅ Test samples: {len(tf_samples)}")

    # Evaluate
    print("\n🚀 Running TensorFlow inference...")
    tf_results = evaluate_tensorflow_model(tf_model, tf_samples, tf_class_map, IMG_SIZE)

    # Compute metrics
    print("📊 Computing TensorFlow metrics...")
    tf_metrics = compute_metrics(tf_results, class_names)

    print(f"\n✨ TensorFlow Results:")
    print(f"  🎯 Accuracy: {tf_metrics['accuracy'] * 100:.2f}%")
    print(f"  📈 Macro F1: {tf_metrics['macro_f1']:.4f}")
    print(f"  📈 Micro F1: {tf_metrics['micro_f1']:.4f}")
    print(f"  ⚡ Inference: {tf_metrics['mean_inference_time_ms']:.2f} ± {tf_metrics['std_inference_time_ms']:.2f} ms")

    # Save TensorFlow results
    print("\n💾 Saving TensorFlow results...")
    save_metrics_json(tf_metrics, tf_dir / 'metrics.json')
    save_per_class_metrics(tf_metrics, class_names, tf_dir / 'per_class_metrics.csv')
    save_per_crop_metrics(tf_metrics, tf_dir / 'per_crop_metrics.csv')

    # Save classification report
    with open(tf_dir / 'classification_report.txt', 'w') as f:
        f.write("TensorFlow Classification Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(tf_metrics['classification_report'])

    plot_confusion_matrix(tf_metrics['confusion_matrix'], class_names,
                          tf_dir / 'confusion_matrix_raw.png', normalized=False)
    plot_confusion_matrix(tf_metrics['confusion_matrix_normalized'], class_names,
                          tf_dir / 'confusion_matrix_normalized.png', normalized=True)
    print("✅ TensorFlow results saved!")

    # Generate TensorFlow Grad-CAMs
    print("\n🔥 Generating TensorFlow Grad-CAM visualizations...")

    # Find correctly and incorrectly classified samples
    correct_indices = np.where(tf_results['predictions'] == tf_results['labels'])[0]
    incorrect_indices = np.where(tf_results['predictions'] != tf_results['labels'])[0]

    num_correct = min(5, len(correct_indices))
    num_incorrect = min(5, len(incorrect_indices))

    if num_correct > 0:
        selected_correct = np.random.choice(correct_indices, num_correct, replace=False)
        for idx in tqdm(selected_correct, desc="TensorFlow Grad-CAM (Correct)"):
            img_path = tf_results['paths'][idx]
            pred_idx = tf_results['predictions'][idx]
            true_idx = tf_results['labels'][idx]

            save_gradcam_tensorflow(tf_model, img_path, pred_idx, true_idx,
                                    tf_gradcam_dir, class_names, IMG_SIZE)

    if num_incorrect > 0:
        selected_incorrect = np.random.choice(incorrect_indices, num_incorrect, replace=False)
        for idx in tqdm(selected_incorrect, desc="TensorFlow Grad-CAM (Incorrect)"):
            img_path = tf_results['paths'][idx]
            pred_idx = tf_results['predictions'][idx]
            true_idx = tf_results['labels'][idx]

            save_gradcam_tensorflow(tf_model, img_path, pred_idx, true_idx,
                                    tf_gradcam_dir, class_names, IMG_SIZE)

    print(f"✅ Generated {num_correct + num_incorrect} TensorFlow Grad-CAM visualizations")

    # ========================================================================
    # COMPARISON REPORT
    # ========================================================================
    print("\n" + "=" * 80)
    print("GENERATING COMPARISON REPORT")
    print("=" * 80)

    generate_comparison_report(pt_metrics, tf_metrics, pt_model_size, tf_model_size,
                               pt_params, tf_params, comp_dir)

    # Additional comparison visualizations
    print("\n📊 Creating comparison visualizations...")

    # Plot accuracy comparison by crop
    fig, ax = plt.subplots(figsize=(12, 6))
    crops = sorted(set(pt_metrics['crop_metrics'].keys()) | set(tf_metrics['crop_metrics'].keys()))
    pt_crop_accs = [pt_metrics['crop_metrics'].get(crop, 0) * 100 for crop in crops]
    tf_crop_accs = [tf_metrics['crop_metrics'].get(crop, 0) * 100 for crop in crops]

    x = np.arange(len(crops))
    width = 0.35

    ax.bar(x - width/2, pt_crop_accs, width, label='PyTorch', alpha=0.8)
    ax.bar(x + width/2, tf_crop_accs, width, label='TensorFlow', alpha=0.8)

    ax.set_xlabel('Crop Type')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Per-Crop Accuracy Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(crops, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(comp_dir / 'crop_accuracy_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("✅ Comparison visualizations saved!")

    print("\n" + "=" * 80)
    print("✅ EVALUATION COMPLETE")
    print("=" * 80)
    print(f"\n📁 Results saved to: {output_dir}")
    print(f"  📂 PyTorch results: {pt_dir}")
    print(f"  📂 TensorFlow results: {tf_dir}")
    print(f"  📂 Comparison report: {comp_dir}")
    print("\n🎉 All done! Check the results folder for detailed metrics and visualizations.")
    print("\n" + "=" * 80)
    print("SUMMARY OF KEY FINDINGS:")
    print("=" * 80)
    print(f"PyTorch Accuracy:    {pt_metrics['accuracy'] * 100:.2f}%")
    print(f"TensorFlow Accuracy: {tf_metrics['accuracy'] * 100:.2f}%")
    print(f"Accuracy Difference: {abs(pt_metrics['accuracy'] - tf_metrics['accuracy']) * 100:.2f}%")
    print(f"\nBest Framework (Accuracy): {'PyTorch' if pt_metrics['accuracy'] > tf_metrics['accuracy'] else 'TensorFlow'}")
    print(f"Best Framework (Speed):    {'PyTorch' if pt_metrics['mean_inference_time_ms'] < tf_metrics['mean_inference_time_ms'] else 'TensorFlow'}")
    print(f"Best Framework (Size):     {'PyTorch' if pt_model_size < tf_model_size else 'TensorFlow'}")
    print("=" * 80)


if __name__ == "__main__":
    main()