import pandas as pd
from PIL import Image
import cv2, os, re, sys
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from tools.storage_adapter import *
thread_local = threading.local()

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from src.ML_processing.mask_model import *
from src.DB_processing.tools import get_reader, reader, append_audit, gpu_pool
from src.DB_processing.database import DatabaseManager

description_labels_dict = {
    'area':{'axilla':['ax', 'xilla', 'armpit'], # Order matters, axilla takes dominance. 'xilla': OCR misreads of the first letters
            'breast':['breast'],
            'supraclavicular':['superclavicular','supraclavicular'],
            'subclavicular':['subclavicular','subclavcular']},
    'laterality':{'left':['lt','left', 'eft', 'ft'],
                  'right':['rt','right', 'ight', 'ght', 'ht']},
    # Whole words before the OCR-fragment lists: matching runs on the text with spaces removed, so "left radial"
    # becomes "leftradial", which holds the trans fragment "tra" and was read as trans (2026-12-09; same fix in
    # CADBUSI-Production ocr_features.py). anti-radial before radial, since it contains it.
    # Oblique stays last, as before ("trans ... oblique" keeps trans).
    # anti-radial also matches the unhyphenated spellings ('antiradial', 'anti radial' -> 'antiradial' once spaces are
    # removed, 'anti_radial', 'a-radial', 'ant-radial'), which used to fall through to radial (~42k frames).
    # Not 'antrad': it matches 'quadrant radial'.
    'orientation':{'anti-radial':['anti-rad','anti-radial','antirad','anti_rad','a-rad','ant-rad'],
                    'radial':['radial'],
                    'long':['long', 'lon', 'ong'],
                    'trans':['trans', 'tran', 'tra', 'ans'],
                    'oblique':['oblique']}
}

def contains_substring(input_string, substring_list):
    # Convert to lowercase, remove all spaces, and replace $ with s
    input_string = str(input_string).lower().replace(' ', '').replace('$', 's')
    
    for substring in substring_list:
        # Also remove spaces and replace $ with s in the substring before matching
        normalized_substring = substring.lower().replace(' ', '').replace('$', 's')
        if normalized_substring in input_string:
            return True
    return False


def label_parser(x, label_dict={}):
    for k in label_dict.keys():
        
        labels = label_dict[k]
        if contains_substring(x,labels):
            return k

    return 'unknown'

def find_time_substring(text):
    text = str(text)
    if text is None:  # If the input is None, return 'unknown'
        return 'unknown'
    
    # Regular expression to match time substrings of the form HH:MM, H.MM, or H*MM
    # with optional spaces
    pattern = r'\d{1,2}\s*[:.*]\s*\d{1,2}'
    
    # Find all matches in the input text
    matches = re.findall(pattern, text)
    
    if len(matches) > 0:
        # Remove spaces from the first match, convert period and asterisk to colon
        time = re.sub(r'\s', '', matches[0]).replace('.', ':').replace('*', ':')
        return time
    
    # Check for alternative substrings
    alternative_substrings = ["uoq", "uiq", "liq", "loq"]
    for substring in alternative_substrings:
        if substring in text:
            return substring
    
    return 'unknown'

    
def find_cm_substring(input_str):
    """Find first substring of the form #cm or # cm or #-#cm or #-# cm, not case sensitive
    
    Args:
        input_str:  string
        
    Returns:
        processed numeric value or np.nan
    """
    # Regular expression to match s
    pattern = r'\d+(-\d+)?\s*cm'
    
    input_str = str(input_str).lower()
    input_str = input_str.replace("scm","5cm") #easyocr sometimes misreads 5cm as scm
    
    # Find all matches in the input string
    matches = re.finditer(pattern, input_str)
    
    # get list of matches
    list_of_matches = [m.group() for m in matches]
    
    if len(list_of_matches)==0:
        return np.nan
    else:
        # Apply the Fix_CM_Data logic here
        value = list_of_matches[0]
        
        # Remove 'cm' and spaces
        value = value.replace('cm', '').replace(' ', '')
        
        # Handle range values (take average)
        if '-' in value:
            range_values = [int(i) for i in value.split('-')]
            value = round(np.mean(range_values))
        else:
            value = int(value)
        
        # Handle invalid values
        if value > 25 or value == 0:
            return np.nan
        
        return value
    
def extract_descript_features( input_str, labels_dict ):
    
    output_dict = {}
    for feature in labels_dict.keys():
        levels_dict = labels_dict[feature]
        output_dict[feature] = label_parser( input_str, levels_dict)

    output_dict['clock_pos'] = find_time_substring(input_str)
    output_dict['nipple_dist'] = find_cm_substring(input_str)
    
    return output_dict


# ULTRASOUND MASK
######################################################



# DARKNESS
######################################################


def process_darkness(image, row):
    try:
        region_x = row['region_location_min_x0']
        region_y = row['region_location_min_y0']
        region_w = row['region_location_max_x1'] - region_x
        region_h = row['region_location_max_y1'] - region_y
    except KeyError:
        return None

    # Extract region directly from original image (most efficient)
    img_us = image[region_y:region_y+region_h, region_x:region_x+region_w]
    
    # Threshold and calculate darkness
    _, img_us_bw = cv2.threshold(img_us, 20, 255, cv2.THRESH_BINARY)
    darkness = 100 * np.sum(img_us_bw == 0) / (region_w * region_h)
    
    return darkness

######################################################

def process_single_image_combined(row, image_folder_path):
    image_name = row['image_name']
    image_path = os.path.join(image_folder_path, image_name)

    # Read image and convert to grayscale
    image = read_image(image_path)
    if image is None:
        return None

    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Process darkness
    darkness = process_darkness(image, row)
    darkness_map = None
    if darkness is not None:
        darkness_map = (image_name, darkness)

    return darkness_map

def process_images_combined(image_folder_path, image_df):
    darknesses = []

    with ThreadPoolExecutor(max_workers=os.cpu_count()//2) as executor:
        futures = {executor.submit(process_single_image_combined, row, image_folder_path): row
                  for _, row in image_df.iterrows()}

        with tqdm(total=len(futures), desc='Finding Darkness') as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    if result is not None:
                        darknesses.append(result)
                pbar.update()

    return darknesses

# OCR
######################################################


def ocr_image(image_file, description_mask, image_folder_path):
    reader_thread = get_reader()

    try:
        image = read_image(os.path.join(image_folder_path, image_file), use_pil=True).convert('L')
        if image is None or not description_mask:
            return [image_file, None]

        width, height = image.size
        x0, y0, x1, y1 = description_mask

        # Expand box by 5%
        bw, bh = x1 - x0, y1 - y0
        expand = 0.05
        x0_exp = max(0, int(x0 - bw * expand))
        y0_exp = max(0, int(y0 - bh * expand))
        x1_exp = min(width, int(x1 + bw * expand))
        y1_exp = min(height, int(y1 + bh * expand))

        cropped_image_np = np.array(image.crop((x0_exp, y0_exp, x1_exp, y1_exp)))
        img_focused = cv2.GaussianBlur(cropped_image_np, (3, 3), 0)

        result = reader_thread.readtext(img_focused, paragraph=True)

        # Fix OCR misread
        result = [[r[0], 'logiq' if r[1].lower() in ('loc', 'lo') else r[1].lower()] for r in result]

        text = ' '.join(r[1] for r in result)
        return [image_file, text]
    except Exception as e:
        print(f"OCR failed for {image_file}: {e}")
        return [image_file, None]

def fill_missing_boxes(description_masks, image_df):
    """Give frames where the detector found no annotation box the region the exam's other frames use.

    The scanner prints the annotation in one place, so the median box of the exam is used, widened by a quarter of its
    width each side and one box height up and down. Without a box a frame reads no text and its area stays 'unknown',
    which is how some axilla frames went untagged. Same rule as CADBUSI-Production ocr_features.py (2026-12-09).
    """
    exam = image_df.drop_duplicates('image_name').set_index('image_name')['accession_number'].to_dict()
    boxes = {}
    for fn, box in description_masks:
        if box:
            boxes.setdefault(exam.get(os.path.basename(fn)), []).append(box)
    out, filled = [], 0
    for fn, box in description_masks:
        found = boxes.get(exam.get(os.path.basename(fn)))
        if not box and found:
            x0, y0, x1, y1 = (int(v) for v in np.median(np.array(found), axis=0))
            w, h = x1 - x0, y1 - y0
            box = [max(0, x0 - w // 4), max(0, y0 - h), x1 + w // 4, y1 + h]
            filled += 1
        out.append((fn, box))
    print(f"Annotation box taken from the exam's other frames for {filled} images")
    append_audit("image_processing.boxes_from_sibling_frames", filled)
    return out


def get_OCR(image_folder_path, description_masks):
    # Create new description_masks with just the basenames
    basename_description_masks = [(os.path.basename(image_file), description_mask) 
                                 for image_file, description_mask in description_masks]
    
    with gpu_pool() as executor:
        # Pass basename to the future, but also provide a way to access the full path inside ocr_image
        futures = {executor.submit(ocr_image, basename, description_mask, image_folder_path): 
                  basename for basename, description_mask in basename_description_masks}
        progress = tqdm(total=len(futures), desc='Performing OCR')

        # Initialize dictionary to store descriptions
        descriptions = {}

        for future in as_completed(futures):
            result = future.result()  # result is now a list with the filename and the description
            descriptions[result[0]] = result[1]  # Store description at corresponding image file
            progress.update()

        progress.close()
        
    return descriptions





# MAIN
######################################################

def analyze_images(database_path):

    with DatabaseManager() as db:
        image_folder_path = f"{database_path}/images/"

        # Load data from database
        image_df = db.get_images_dataframe()
        breast_df = db.get_study_cases_dataframe()

        append_audit("image_processing.input_images", len(image_df))

        # Finding OCR Masks
        _, description_masks = find_masks(image_folder_path, 'mask_model', image_df, 1920, 1080)
        append_audit("image_processing.extracted_description_masks", len(description_masks))
        description_masks = fill_missing_boxes(description_masks, image_df)

        # Performing OCR
        descriptions = get_OCR(image_folder_path, description_masks)
        valid_descriptions = sum(1 for desc in descriptions.values() if desc)
        append_audit("image_processing.extracted_ocr_descriptions", valid_descriptions)

        # Finding Darkness
        darknesses = process_images_combined(image_folder_path, image_df)
        append_audit("image_processing.extracted_darkness_measurements", len(darknesses))

        # Convert lists of tuples to dictionaries
        darknesses_dict = {filename: value for filename, value in darknesses}

        # Update dataframe using map
        image_df['description'] = image_df['image_name'].map(descriptions)
        image_df['darkness'] = image_df['image_name'].map(darknesses_dict)

        # Construct a temporary DataFrame with the feature extraction
        temp_df = image_df['description'].apply(lambda x: extract_descript_features(x, labels_dict=description_labels_dict)).apply(pd.Series)
        for column in temp_df.columns:
            image_df[column] = temp_df[column]

        # Overwrite non bilateral cases with known lateralities
        laterality_mapping = breast_df[breast_df['study_laterality'].isin(['LEFT', 'RIGHT'])].set_index('accession_number')['study_laterality'].to_dict()
        image_df['laterality'] = image_df.apply(
            lambda row: laterality_mapping.get(row['accession_number']).lower()
            if row['accession_number'] in laterality_mapping
            else row['laterality'],
            axis=1
        )

        # Count unknown lateralities after correction
        unknown_after = image_df[image_df['laterality'] == 'unknown'].shape[0]
        append_audit("image_processing.bilateral_with_missing_lat", unknown_after)

        # Update database with processed results using upsert
        image_updates = image_df.to_dict('records')
        updated_count = db.insert_images_batch(image_updates, upsert=True)
        print(f"Updated {updated_count} images in database")