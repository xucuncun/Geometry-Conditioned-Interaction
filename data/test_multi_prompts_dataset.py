import argparse
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as coco_mask

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.dataset_multi_prompts import MultiPrompts_Dataset

RSICL = ROOT / "data" / "RsIcl"
SOURCE = ROOT / "refer" / "data" / "rrsisd"
SOURCE_IMAGES = ROOT / "refer" / "data" / "images" / "rrsisd" / "JPEGImages"


def load_rsicl():
    with open(RSICL / "instances.json", "r", encoding="utf-8") as f:
        instances = json.load(f)
    with open(RSICL / "refs(unc).p", "rb") as f:
        refs = pickle.load(f)
    anns = {int(a["image_id"]): a for a in instances["annotations"]}
    refs_by_image = {int(r["image_id"]): r for r in refs}
    return instances, refs, anns, refs_by_image


def load_source():
    with open(SOURCE / "instances.json", "r", encoding="utf-8") as f:
        instances = json.load(f)
    with open(SOURCE / "refs(unc).p", "rb") as f:
        refs = pickle.load(f)
    anns = {int(a["image_id"]): a for a in instances["annotations"]}
    refs_by_image = {int(r["image_id"]): r for r in refs}
    images = {int(i["id"]): i for i in instances["images"]}
    return instances, refs, anns, refs_by_image, images


def decode_segmentation(segmentation):
    rle = segmentation[0] if isinstance(segmentation, list) else segmentation
    counts = rle["counts"].encode("utf-8") if isinstance(rle["counts"], str) else rle["counts"]
    decoded = coco_mask.decode({"size": rle["size"], "counts": counts})
    if decoded.ndim == 3:
        decoded = np.sum(decoded, axis=2)
    return (decoded > 0).astype(np.uint8)


def parse_box_line(line):
    parts = line.split()
    image_id = int(parts[0])
    box = [int(float(x.rstrip(","))) for x in parts[1:5]]
    return image_id, box


def parse_mask_line(line):
    return int(line.split()[0])


def parse_point_line(line):
    parts = line.split()
    return int(parts[0]), [float(parts[1]), float(parts[2].rstrip(","))]


def read_prompt_lines(prompt_type):
    for split in ("train", "val", "test"):
        path = RSICL / prompt_type / f"{split}.txt"
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    yield split, line_no, line


def assert_prompt_files_match_instances():
    _instances, _refs, anns, _refs_by_image = load_rsicl()

    checked = {
        "box_prompt": 0,
        "circle_prompt": 0,
        "line_prompt": 0,
        "point_prompt": 0,
    }

    for split, line_no, line in read_prompt_lines("box_prompt"):
        image_id, box = parse_box_line(line)
        ann = anns[image_id]
        assert ann["prompt_type"] == "box_prompt", (split, line_no, image_id)
        assert ann["prompt_bbox"] == box, (split, line_no, image_id, ann["prompt_bbox"], box)
        checked["box_prompt"] += 1

    for prompt_type in ("circle_prompt", "line_prompt"):
        for split, line_no, line in read_prompt_lines(prompt_type):
            image_id = parse_mask_line(line)
            ann = anns[image_id]
            assert ann["prompt_type"] == prompt_type, (split, line_no, image_id)
            decoded = decode_segmentation(ann["prompt_segmentation"])
            mask_path = RSICL / prompt_type / "mask" / f"{image_id:05d}.jpg"
            direct = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            assert direct is not None, mask_path
            direct = (direct > 0).astype(np.uint8)
            assert decoded.shape == direct.shape, (split, line_no, image_id, decoded.shape, direct.shape)
            assert np.array_equal(decoded, direct), (split, line_no, image_id)
            checked[prompt_type] += 1

    for split, line_no, line in read_prompt_lines("point_prompt"):
        image_id, point = parse_point_line(line)
        ann = anns[image_id]
        assert ann["prompt_type"] == "point_prompt", (split, line_no, image_id)
        assert np.allclose(ann["prompt_point"], point, atol=1e-5), (
            split,
            line_no,
            image_id,
            ann["prompt_point"],
            point,
        )
        checked["point_prompt"] += 1

    print("prompt file checks:", checked)


def assert_dataset_base_fields_match_source(sample_per_split):
    _rs_instances, _rs_refs, _rs_anns, _rs_refs_by_image = load_rsicl()
    _src_instances, _src_refs, src_anns, src_refs_by_image, src_images = load_source()

    args = SimpleNamespace(rsicl_data_root=str(RSICL), img_size=None)
    for split in ("train", "val", "test"):
        dataset = MultiPrompts_Dataset(args, split=split, eval_mode=False)
        limit = min(sample_per_split, len(dataset))
        for idx in range(limit):
            (
                img,
                target,
                tensor_embeddings,
                attention_mask,
                _prompt_type,
                _point_prompt,
                _box_prompt,
                _circle_prompt,
                _line_prompt,
            ) = dataset[idx]

            ref = dataset.refs[idx]
            image_id = int(ref["image_id"])
            src_img_info = src_images[image_id]
            src_img = Image.open(SOURCE_IMAGES / src_img_info["file_name"]).convert("RGB")
            src_mask = decode_segmentation(src_anns[image_id]["segmentation"])
            src_target = (np.array(target) > 0).astype(np.uint8)

            assert np.array_equal(np.array(img), np.array(src_img)), (split, idx, image_id, "img")
            assert np.array_equal(src_target, src_mask), (split, idx, image_id, "target")

            src_sentence = src_refs_by_image[image_id]["sentences"][0].get("raw")
            inputs = dataset.tokenizer(src_sentence, return_tensors="pt", truncation=True)
            input_ids = inputs["input_ids"].squeeze()
            input_ids = [input_ids.item()] if input_ids.dim() == 0 else input_ids.tolist()
            input_ids = input_ids[:dataset.max_tokens]
            padded = [0] * dataset.max_tokens
            att = [0] * dataset.max_tokens
            padded[:len(input_ids)] = input_ids
            att[:len(input_ids)] = [1] * len(input_ids)

            expected_embeddings = torch.tensor(padded).unsqueeze(0)
            expected_attention = torch.tensor(att).unsqueeze(0)
            assert torch.equal(tensor_embeddings, expected_embeddings), (split, idx, image_id, "tensor_embeddings")
            assert torch.equal(attention_mask, expected_attention), (split, idx, image_id, "attention_mask")

        print(f"dataset base-field checks: split={split}, checked={limit}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-per-split", type=int, default=20)
    parser.add_argument("--skip-dataset-check", action="store_true")
    args = parser.parse_args()

    assert_prompt_files_match_instances()
    if not args.skip_dataset_check:
        assert_dataset_base_fields_match_source(args.sample_per_split)
    print("all checks passed")


if __name__ == "__main__":
    main()
