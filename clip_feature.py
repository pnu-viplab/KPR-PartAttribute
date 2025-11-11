# Re-import necessary modules after code state reset
import os, clip, torch, json, csv, glob, cv2
from tqdm import tqdm
from PIL import Image
import numpy as np
from typing import List, Dict, Tuple

GPT_EMBED_DIM = 1536 

embedding_cache_path = "gpt_attribute_embedding_cache.pt"
embedding_cache = torch.load(embedding_cache_path)

# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"
# Keypoint label index (COCO-style)
keypoints_dict = {'nose': 0, 'left_eye': 1, 'right_eye': 2, 'left_ear': 3, 'right_ear': 4, 'left_shoulder': 5, 'right_shoulder': 6, 'left_elbow': 7, 
                  'right_elbow': 8, 'left_wrist': 9, 'right_wrist': 10, 'left_hip': 11, 'right_hip': 12, 'left_knee': 13, 'right_knee': 14, 'left_ankle': 15, 'right_ankle': 16}

colors = ["black", "white", "red", "blue", "green", "yellow"]
clothing_styles = ["formal", "casual", "sporty"]
shoe_types = ["sneaker", "boot", "sandal", "loafer", "high heel"]

attribute_templates_grouped = {
        "nose": {
            f"nose__{i}": s for i, s in enumerate([
                "The person has facial hair.",
                "The face has no visible facial hair."
            ])
        },
        "left_eye": {
            f"left_eye__{i}": s for i, s in enumerate([
                "The person is wearing eyewear on the left eye.",
                "The person is not wearing anything on the left eye."
            ])
        },
        "right_eye": {
            f"right_eye__{i}": s for i, s in enumerate([
                "The person is wearing eyewear on the right eye.",
                "The person is not wearing anything on the right eye."
            ])
        },
        "left_ear": {
            f"left_ear__{i}": s for i, s in enumerate([
                "The left ear is visible.",
                "The left ear is not visible."
            ])
        },
        "right_ear": {
            f"right_ear__{i}": s for i, s in enumerate([
                "The right ear is visible.",
                "The right ear is not visible."
            ])
        },
        "left_shoulder": {
            f"left_shoulder__{i}": f"The person is wearing a {c} shirt."
            for i, c in enumerate(colors)
        },
        "right_shoulder": {
            f"right_shoulder__{i}": f"The person is wearing a {c} shirt."
            for i, c in enumerate(colors)
        },
        "left_elbow": {
            f"left_elbow__{i}": s for i, s in enumerate([
                "The left arm is wearing short sleeves.",
                "The left arm is covered by long sleeves."
            ])
        },
        "right_elbow": {
            f"right_elbow__{i}": s for i, s in enumerate([
                "The right arm is wearing short sleeves.",
                "The right arm is covered by long sleeves."
            ])
        },
        "left_wrist": {
            f"left_wrist__{i}": s for i, s in enumerate([
                "The left wrist has an accessory.",
                "The left wrist is bare."
            ])
        },
        "right_wrist": {
            f"right_wrist__{i}": s for i, s in enumerate([
                "The right wrist has an accessory.",
                "The right wrist is bare."
            ])
        },
        "left_hip": {
            f"left_hip__{i}": f"The person is wearing {c} pants." for i, c in enumerate(colors)
        },
        "right_hip": {
            f"right_hip__{i}": f"The person is wearing {c} pants." for i, c in enumerate(colors)
        },
        "left_knee": {
            f"left_knee__{i}": s for i, s in enumerate([
                "The left knee is covered by pants.",
                "The left knee is visible in shorts."
            ])
        },
        "right_knee": {
            f"right_knee__{i}": s for i, s in enumerate([
                "The right knee is covered by pants.",
                "The right knee is visible in shorts."
            ])
        },
        "left_ankle": {
            f"left_ankle__{i}": f"The person is wearing {shoe}."
            for i, shoe in enumerate(shoe_types)
        },
        "right_ankle": {
            f"right_ankle__{i}": f"The person is wearing {shoe}."
            for i, shoe in enumerate(shoe_types)
        },
    }

# Helper: crop region around a keypoint
def crop_keypoint(image, x, y, mask_path, radius=20):
    image_np = np.array(image)
    parsing_label = np.load(mask_path)
    max_mask = np.max(parsing_label, axis=0)

    threshold = 0.2
    binary_mask = (max_mask >= threshold)#.astype(np.uint8)

    if binary_mask.shape != image_np.shape[:2]:
        from skimage.transform import resize
        binary_mask = resize(binary_mask, image_np.shape[:2], order=0, preserve_range=True).astype(bool)
    W, H = image.size

    # 좌표가 NaN이거나 비정상일 경우 방어
    if not np.isfinite(x) or not np.isfinite(y):
        return image  # fallback to full image

    left = int(max(min(x - radius, W - 1), 0))
    right = int(max(min(x + radius, W), left + 1))  # 최소 1픽셀 보장
    top = int(max(min(y - radius, H - 1), 0))
    bottom = int(max(min(y + radius, H), top + 1))

    # 이미지 crop
    cropped_img = image_np[top:bottom, left:right]  # shape: (h, w, 3)

    return Image.fromarray(cropped_img)
    
# CLIP-based attribute extraction
def extract_attributes_from_keypoint(model, preprocess, image, keypoint_name, coord, mask, radius=20, conf_threshold=0.3):
    x, y, v = coord
    if v < conf_threshold or keypoint_name not in attribute_templates_grouped:
        return keypoint_name, {}

    patch = crop_keypoint(image, x, y, mask)
    if isinstance(patch, np.ndarray):
        patch = Image.fromarray(patch)
    input_img = preprocess(patch).unsqueeze(0).to(device)

    prompt_dict = attribute_templates_grouped[keypoint_name]
    prompts = list(prompt_dict.values())
    prompt_keys = list(prompt_dict.keys())

    with torch.no_grad():
        image_features = model.encode_image(input_img)
        image_features /= image_features.norm(dim=-1, keepdim=True)

        tokenized = clip.tokenize(prompts).to(device)
        text_features = model.encode_text(tokenized)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)

        best_index = similarity[0].argmax().item()
        selected_key = prompt_keys[best_index]
        selected_sentence = prompts[best_index]

    return keypoint_name, {selected_key: selected_sentence}

# 저장 함수: JSON (매번 추가)
def save_attribute_json(result: Dict, filename: str):
    with open(filename, "a") as f:
        f.write(json.dumps(result) + "\n")

# 저장 함수: CSV (매번 추가)
def save_attribute_csv_dual(result: Dict, keyid_csv: str, sentence_csv: str, save_pt_dir):
    all_keys = list(keypoints_dict.keys())

    # 헤더 생성
    for path in [keyid_csv, sentence_csv]:
        if not os.path.exists(path):
            with open(path, "w", newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["image_name"] + all_keys)

    image_name = os.path.basename(result["image_path"])
    key_id_row = [image_name]
    sentence_row = [image_name]

    part_vecs = []
    for part in all_keys:
        attr_dict = result["attributes"].get(part, {})
        if isinstance(attr_dict, dict) and len(attr_dict) > 0:
            key_id, sentence = list(attr_dict.items())[0]
        else:
            key_id, sentence = "None", "None"

        key_id_row.append(key_id)
        sentence_row.append(sentence)
        #key = keypoints_dict[part]
        vec = embedding_cache.get(key_id, torch.zeros(GPT_EMBED_DIM))
        if vec is None:
            print(f"[Warning] Missing GPT embedding for {key_id}")
            vec = torch.zeros(GPT_EMBED_DIM)

        part_vecs.append(vec)

    torch.save(torch.stack(part_vecs), os.path.join(save_pt_dir, image_name.replace(".jpg", ".pt")))

    with open(keyid_csv, "a", newline='') as f1:
        csv.writer(f1).writerow(key_id_row)

    with open(sentence_csv, "a", newline='') as f2:
        csv.writer(f2).writerow(sentence_row)

# Batch 처리 함수: 이미지 경로와 keypoint 리스트를 받아 부위별 attribute 추출 및 저장
def extract_attributes_batch(
    model, preprocess, save_pt_dir,
    image_paths: List[str],
    keypoints_list: List[List[List[float]]],
    mask_root: List[str],
    radius: int = 10,
    json_filename: str = "clip_attributes_test.json",
    keyid_csv_filename: str = "clip_keyids_test.csv",
    sentence_csv_filename: str = "clip_sentences_test.csv",
    conf_threshold: float = 0.3
):
    """
    Args:
        image_paths: list of image file paths
        keypoints_list: list of keypoint coordinates for each image
        radius: crop size radius
        json_filename: JSON 저장 파일 이름
        csv_filename: CSV 저장 파일 이름
        conf_threshold : .
    """

    for image_path, keypoints, mask in tqdm(zip(image_paths, keypoints_list, mask_root), total=len(image_paths), desc="Extracting attributes"):
        image = Image.open(image_path).convert("RGB")
        attributes = {}
        for name, idx in keypoints_dict.items():
            keypoint_name, attr_group = extract_attributes_from_keypoint(model, preprocess, image, name, keypoints[idx], mask, radius=radius, conf_threshold=conf_threshold)
            attributes[keypoint_name] = attr_group
        result = {"image_path": image_path, "attributes": attributes}
        save_attribute_json(result, json_filename)
        save_attribute_csv_dual(result, keyid_csv_filename, sentence_csv_filename, save_pt_dir)

def load_occluded_duke_subset(image_root: str, annotation_root: str, mask_root: str, max_samples: int = 1000) -> Tuple[List[str], List[List[List[float]]]]:
    """
    Load a subset of images and keypoints from the Occluded Duke ReID dataset.
    """

    image_files = sorted(glob.glob(os.path.join(image_root, "*.jpg")))[:max_samples]
    print("Found Image Files (first few):", image_files[:5])  # 이미지 파일 리스트 확인
    print('image_root', image_root)
    image_paths_loaded = []
    keypoints_list_loaded = []
    masks_list_loaded = []

    for img_path in tqdm(image_files, desc="Loading image+keypoints"):
        basename = os.path.basename(img_path)
        anno_filename = basename + "_keypoints.json"
        json_path = os.path.join(annotation_root, anno_filename)
        mask_filename = basename.replace(".jpg", ".npy")
        mask_path = os.path.join(mask_root, mask_filename)

        if not os.path.exists(json_path):
            continue

        with open(json_path, "r") as f:
            data = json.load(f)
            if len(data) == 0 or "keypoints" not in data[0]:
                continue
            keypoints = data[0]["keypoints"]
            image_paths_loaded.append(img_path)
            keypoints_list_loaded.append(keypoints)
            masks_list_loaded.append(mask_path)

    return image_paths_loaded, keypoints_list_loaded, masks_list_loaded

import os
from multiprocessing import Process

splits = ["bounding_box_train", "bounding_box_test", "query"]

# Occluded_Duke
base_path = "../datasets/reid/Occluded_Duke"
ann_base = os.path.join(base_path, "external_annotation/pifpaf_keypoints_pifpaf_maskrcnn_filtering_v3")
mask_base = os.path.join(base_path, "masks/bpbreid_masks")

def run_split(split, gpu_id) :

    torch.cuda.set_device(gpu_id)

    model, preprocess = clip.load("ViT-B/16", device=f"cuda:{gpu_id}")

    # 저장 파일 이름 설정
    json_output_filename = f"0708/occduke/clip_{split}.json"
    keyid_csv_filename = f"0708/occduke/clip_{split}_keyids.csv"
    sentence_csv_filename = f"0708/occduke/clip_{split}_sentence.csv"
    embed_pt_dir = f"0708/occduke/clip_occduke_vecs_{split}_pt"

    # 기존 파일이 있다면 삭제 (append 모드로 열기 전에 초기화)
    if os.path.exists(json_output_filename):
        os.remove(json_output_filename)
    if os.path.exists(keyid_csv_filename):
        os.remove(keyid_csv_filename)
    if os.path.exists(sentence_csv_filename):
        os.remove(sentence_csv_filename)
    os.makedirs(embed_pt_dir, exist_ok=True)

    image_dir = os.path.join(base_path, split)
    keypoint_dir = os.path.join(ann_base, split)
    mask_dir = os.path.join(mask_base, split)

    # 최대 샘플 수 (전체 데이터셋 처리)
    max_samples = 17661

    # 이미지 경로와 키포인트 리스트 로드
    image_paths, keypoints_list, masks_list = load_occluded_duke_subset(
        image_root=image_dir,
        annotation_root=keypoint_dir,
        mask_root=mask_dir,
        max_samples=max_samples
    )

    # Attribute 추출 및 저장 (매 이미지마다)
    extract_attributes_batch(
        model, preprocess, embed_pt_dir, image_paths, keypoints_list, masks_list, 
        json_filename=json_output_filename, 
        keyid_csv_filename=keyid_csv_filename, 
        sentence_csv_filename=sentence_csv_filename)

    print(f"Attributes saved to {json_output_filename} (JSON) and {keyid_csv_filename} (CSV)")

if __name__ == "__main__":
    from multiprocessing import set_start_method
    set_start_method("spawn", force=True)  # MacOS/Unix 호환성

    gpu_ids = [0, 1] # CUDA_VISIBLE_DEVICES=3,4

    processes = []
    for i, split in enumerate(splits):
        gpu_id = gpu_ids[i % len(gpu_ids)]
        p = Process(target=run_split, args=(split, gpu_id))
        processes.append(p)

    for p in processes:
        p.start()
    for p in processes:
        p.join()