import os
import glob
import numpy as np
import pandas as pd
import tensorflow as tf

# =========================================================================
# 1. CONSTANTS & PATHOLOGY DEFINITIONS
# =========================================================================
IMG_SIZE = (224, 224)

PATHOLOGY_COLS = [
    'atelectasis', 'cardiomegaly', 'consolidation', 'edema', 'effusion',
    'emphysema', 'fibrosis', 'hernia', 'infiltration', 'mass',
    'nodule', 'pleural_thickening', 'pneumonia', 'pneumothorax'
]

# =========================================================================
# 2. METADATA & FILE PATH RESOLVER
# =========================================================================
def load_split_data(
    splits_csv='/kaggle/working/results/splits_metadata.csv',
    use_subset_15k=True
):
    """
    Loads saved patient-aware split metadata and maps each image to its full path.
    """
    df = pd.read_csv(splits_csv)
    
    if use_subset_15k:
        df = df[df['is_subset_15k'] == True].copy().reset_index(drop=True)

    # Locate NIH image folders inside Kaggle input directory
    data_dir = '/kaggle/input/datasets/nih-chest-xrays/data'
    if not os.path.exists(data_dir):
        data_dir = '/kaggle/input/nih-chest-xrays'

    all_image_paths = glob.glob(os.path.join(data_dir, 'images_*', 'images', '*.png'))
    path_map = {os.path.basename(p): p for p in all_image_paths}
    df['file_path'] = df['img_idx'].map(path_map)

    assert df['file_path'].isna().sum() == 0, "Missing image paths detected!"

    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    val_df = df[df['split'] == 'val'].reset_index(drop=True)
    test_df = df[df['split'] == 'test'].reset_index(drop=True)

    return train_df, val_df, test_df

# =========================================================================
# 3. IMAGE DECODING, RESNET PREPROCESSING & AUGMENTATION
# =========================================================================
def parse_image(file_path, label):
    """
    Reads PNG, resizes to 224x224, and applies ImageNet ResNet-50 preprocessing.
    """
    image_bytes = tf.io.read_file(file_path)
    image = tf.image.decode_png(image_bytes, channels=3)
    image = tf.image.resize(image, IMG_SIZE)
    # ResNet-50 expects BGR zero-centered pixel values (ImageNet standard)
    image = tf.keras.applications.resnet50.preprocess_input(image)
    return image, label

def augment_image(image, label):
    """
    Applies mild clinically safe spatial augmentations (horizontal flip & brightness).
    """
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=10.0)
    return image, label

# =========================================================================
# 4. OPTIMIZED TF.DATA PIPELINE WITH RAM CACHING
# =========================================================================
def build_dataset(dataframe, batch_size=64, is_training=False, cache_in_ram=True):
    """
    Constructs a high-throughput tf.data.Dataset with optional RAM caching.
    """
    file_paths = dataframe['file_path'].values
    labels = dataframe[PATHOLOGY_COLS].values.astype(np.float32)

    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    ds = ds.map(parse_image, num_parallel_calls=tf.data.AUTOTUNE)

    if cache_in_ram:
        ds = ds.cache()

    if is_training:
        ds = ds.shuffle(buffer_size=2048, reshuffle_each_iteration=True)
        ds = ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size)
    ds = ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds