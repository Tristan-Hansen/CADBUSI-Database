"""
OCR-mask detection using YOLOv11.

The model was trained on bottom-half-cropped ultrasound images.
At inference we crop the bottom half, run YOLO, then map the
detected box coordinates back to full-image space.
"""

import os
from functools import lru_cache
import numpy as np
from PIL import Image
from ultralytics import YOLO
from tqdm import tqdm
from tools.storage_adapter import read_image, list_files, StorageClient
from src.DB_processing.tools import gpu_pool

env = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(env, "models", "ocr_mask_yolo_2026_4_13.pt")
CONF = 0.25
BATCH_SIZE = 16


def get_first_image_in_each_folder(video_folder_path):
    first_images = []
    video_folder_path = os.path.normpath(video_folder_path)

    storage = StorageClient.get_instance()

    prefix = video_folder_path.replace('\\', '/').rstrip('/') + '/'

    iterator = storage._bucket.list_blobs(prefix=prefix, delimiter='/')
    blobs = list(iterator)
    prefixes = iterator.prefixes

    for folder_prefix in prefixes:
        folder_name = folder_prefix.rstrip('/').split('/')[-1]
        first_image_path = f"{folder_name}/{folder_name}_0.png"
        first_images.append(first_image_path)

    return first_images


@lru_cache(maxsize=1)
def load_mask_model():
    return YOLO(MODEL_PATH)


def _bottom_half(path):
    """(pixels of the bottom half, its first row), or (None, 0) if the image can't be read."""
    try:
        img = read_image(path, use_pil=True)
        if img is None:
            return None, 0
        if img.mode != 'RGB':
            img = img.convert('RGB')
        w, h = img.size
        return np.array(img.crop((0, h // 2, w, h))), h // 2
    except Exception as e:
        print(f"  [err load] {path}: {e}")
        return None, 0


def _find_boxes(task):
    """[(filename, best box)] for one batch of images. Runs in a worker process."""
    images_dir, filenames = task
    images = [_bottom_half(os.path.join(images_dir, fn)) for fn in filenames]
    found = [i for i, (pixels, _) in enumerate(images) if pixels is not None]
    boxes = [[] for _ in filenames]
    # rect=False: always pad to a square, as in training; otherwise the box depends on the rest of the batch
    results = load_mask_model().predict([images[i][0] for i in found], conf=CONF, rect=False, verbose=False) if found else []
    for i, r in zip(found, results):
        if len(r.boxes):
            x0, y0, x1, y1 = r.boxes.xyxy[r.boxes.conf.argmax()].tolist()
            top = images[i][1]
            boxes[i] = [int(x0), int(y0 + top), int(x1), int(y1 + top)]
    return list(zip(filenames, boxes))


def find_masks(images_dir, model_name, db_to_process, max_width, max_height,
               video_format=False):
    """
    Find OCR text-region bounding boxes in images using YOLO.

    Args:
        images_dir: Directory containing images
        model_name: Unused (kept for interface compatibility)
        db_to_process: DataFrame with image data (image_name or images_path column)
        max_width: Unused (kept for interface compatibility)
        max_height: Unused (kept for interface compatibility)
        video_format: Whether processing video frames

    Returns:
        Tuple of ([], description_masks) where description_masks is a list
        of (filename, bbox) tuples. bbox is [x0, y0, x1, y1] in full-image
        pixel coords, or [] if no detection.
    """
    # Resolve which files to process
    if video_format:
        all_first_images = get_first_image_in_each_folder(images_dir)
        images_to_process = set(db_to_process['images_path'].tolist())
        file_list = [img for img in all_first_images
                     if img.split('/')[0] in images_to_process]
    else:
        all_files = list_files(images_dir)
        file_dict = {os.path.basename(img): img for img in all_files}
        file_list = [img_name for img_name in db_to_process['image_name'].values
                     if img_name in file_dict]

    batches = [(images_dir, file_list[i:i + BATCH_SIZE]) for i in range(0, len(file_list), BATCH_SIZE)]
    with gpu_pool() as pool:
        description_masks = [x for boxes in tqdm(pool.map(_find_boxes, batches), total=len(batches), desc='Finding OCR Masks')
                             for x in boxes]

    return [], description_masks
