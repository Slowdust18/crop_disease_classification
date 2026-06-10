import os
import json  # ✅ Added for saving the map
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks

# -------------------------
# Paths & Hyperparameters
# -------------------------
ROOT_DATA_DIR = os.path.join(os.getcwd(), 'dataset_fixed')
IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 50
INITIAL_LR = 1e-3
MODEL_SAVE_NAME = 'se_resnet_lite_wjson.keras'  # ✅ New Name
MAPPING_SAVE_NAME = 'tf_class_indices.json'       # ✅ New JSON Map Name

# -------------------------
# Preprocessing
# -------------------------
def preprocess_image(image, label):
    if image.shape[-1] == 1:
        image = tf.image.grayscale_to_rgb(image)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    # Note: TensorFlow uses [0, 1] scaling here. 
    # Ensure your inference script also divides by 255.0!
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

def prepare_dataset(ds, shuffle=False):
    if shuffle:
        ds = ds.shuffle(buffer_size=1000)
    return ds.map(preprocess_image).prefetch(tf.data.AUTOTUNE)

# -------------------------
# Load datasets
# -------------------------
def load_datasets():
    datasets = {}
    class_names = None
    for ds_type in ['train', 'val', 'test']:
        ds_path = os.path.join(ROOT_DATA_DIR, ds_type)
        if not os.path.exists(ds_path):
             raise FileNotFoundError(f"Directory not found: {ds_path}")

        ds = tf.keras.utils.image_dataset_from_directory(
            ds_path,
            image_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE,
            label_mode='int',
            shuffle=(ds_type == 'train')
        )
        if ds_type == 'train':
            class_names = ds.class_names
        datasets[ds_type] = prepare_dataset(ds, shuffle=(ds_type == 'train'))

    return datasets['train'], datasets['val'], datasets['test'], class_names

# -------------------------
# NEW: Squeeze-and-Excitation (SE) Block
# -------------------------
def se_block(input_tensor, reduction_ratio=16):
    """
    Creates a Squeeze-and-Excitation block.
    This block learns to re-weight channels, boosting important ones.
    """
    channels = input_tensor.shape[-1]
    
    # Squeeze: Global Average Pooling
    se = layers.GlobalAveragePooling2D()(input_tensor)
    se = layers.Reshape((1, 1, channels))(se)
    
    # Excite: Two Dense layers for learning weights
    se = layers.Dense(channels // reduction_ratio, activation='relu', kernel_initializer='he_normal', use_bias=False)(se)
    se = layers.Dense(channels, activation='sigmoid', kernel_initializer='he_normal', use_bias=False)(se)
    
    # Scale: Reweight the original input tensor
    return layers.multiply([input_tensor, se])

# -------------------------
# MODIFIED: ResNet Block now with SE
# -------------------------
def resnet_se_block(inputs, filters, strides=1, reduction_ratio=16):
    """A ResNet block with a Squeeze-and-Excitation module."""
    # Shortcut path
    shortcut = inputs
    if strides > 1 or inputs.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, (1, 1), strides=strides, padding='same')(inputs)
        shortcut = layers.BatchNormalization()(shortcut)

    # Main path
    x = layers.Conv2D(filters, (3, 3), strides=strides, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2D(filters, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)

    # --- ADDED SE BLOCK ---
    # Apply attention *before* adding the shortcut
    x = se_block(x, reduction_ratio=reduction_ratio)

    # Add shortcut to main path
    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)
    return x

# -------------------------
# MODIFIED: Model uses SE Blocks
# -------------------------
def create_se_resnet_lite(num_classes):
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    
    # Augmentation
    x = layers.RandomFlip("horizontal_and_vertical")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)
    
    # Initial Conv Layer
    x = layers.Conv2D(64, (7, 7), strides=2, padding='same')(x) 
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((3, 3), strides=2, padding='same')(x)

    # Residual Blocks (now using the new SE-enhanced block)
    x = resnet_se_block(x, 64)
    x = resnet_se_block(x, 64)
    
    x = resnet_se_block(x, 128, strides=2)
    x = resnet_se_block(x, 128)
    
    x = resnet_se_block(x, 256, strides=2)
    x = resnet_se_block(x, 256)

    # Classifier Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return models.Model(inputs, outputs, name="SE_ResNet_Lite")

# -------------------------
# Main Training Pipeline
# -------------------------
if __name__ == "__main__":
    # Memory growth fix
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)

    train_ds, val_ds, test_ds, all_classes = load_datasets()
    
    # ---------------------------------------------------------
    # ✅ STEP: SAVE THE CLASS MAPPING (Crucial for Paper)
    # ---------------------------------------------------------
    num_classes = len(all_classes)
    print(f"Detected {num_classes} disease classes.")
    
    # Create dictionary: {'Apple': 0, 'Banana': 1, ...}
    class_mapping = {name: i for i, name in enumerate(all_classes)}
    
    with open(MAPPING_SAVE_NAME, 'w') as f:
        json.dump(class_mapping, f)
    
    print(f"📝 Class mapping saved to {MAPPING_SAVE_NAME}")
    # ---------------------------------------------------------

    # Call the new model
    model = create_se_resnet_lite(num_classes)
    model.summary()

    optimizer = optimizers.Adam(learning_rate=INITIAL_LR)

    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks_list = [
        callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=4, min_lr=1e-6)
    ]

    print("\n🔹 Training SE-ResNet-Lite Standardized Model...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks_list
    )

    # Save with a new name
    model.save(MODEL_SAVE_NAME) # ✅ Uses 'se_resnet_lite_wjson.keras'
    print(f"\n💾 Model saved to {MODEL_SAVE_NAME}")
    
    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"✅ Test Accuracy: {test_acc:.4f}")