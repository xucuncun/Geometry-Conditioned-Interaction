import os
import pickle
import json

import cv2
import numpy as np
import torch
import torch.utils.data as data
from PIL import Image
from pycocotools import mask as coco_mask


class LocalClipTokenizer:
    def __init__(self, tokenizer_json):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(tokenizer_json)

    def __call__(self, text, return_tensors=None, truncation=True):
        ids = self.tokenizer.encode(text).ids
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


def load_clip_tokenizer(path):
    try:
        from transformers import CLIPTokenizer

        return CLIPTokenizer.from_pretrained(path)
    except Exception:
        tokenizer_json = os.path.join(path, "tokenizer.json")
        if not os.path.isfile(tokenizer_json):
            raise
        return LocalClipTokenizer(tokenizer_json)


def _default_rsicl_root(args):
    if hasattr(args, "rsicl_data_root"):
        return args.rsicl_data_root
    return os.path.join(os.getcwd(), "data", "RsIcl")


def _load_rle(segmentation):
    rle = segmentation
    if isinstance(rle, list):
        rle = rle[0]
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = counts.encode("utf-8")
    return {"size": rle["size"], "counts": counts}


def decode_segmentation(segmentation):
    decoded = coco_mask.decode(_load_rle(segmentation))
    if decoded.ndim == 3:
        decoded = np.sum(decoded, axis=2)
    return (decoded > 0).astype(np.uint8)


def _mask_to_pil(mask_np):
    annot = np.zeros(mask_np.shape, dtype=np.uint8)
    annot[mask_np > 0] = 1
    return Image.fromarray(annot, mode="P")


class MultiPrompts_Dataset(data.Dataset):
    def __init__(
        self,
        args,
        image_transforms=None,
        target_transforms=None,
        split="train",
        eval_mode=False,
    ):
        self.classes = []
        self.image_transforms = image_transforms
        self.target_transform = target_transforms
        self.split = split
        self.eval_mode = eval_mode
        self.max_tokens = 28
        self.requested_img_size = getattr(args, "img_size", None)

        self.data_root = _default_rsicl_root(args)
        self.image_dir = os.path.join(self.data_root, "JPEGImages")

        with open(os.path.join(self.data_root, "instances.json"), "r", encoding="utf-8") as f:
            instances = json.load(f)
        with open(os.path.join(self.data_root, "refs(unc).p"), "rb") as f:
            refs = pickle.load(f)

        self.annotations = {int(ann["image_id"]): ann for ann in instances["annotations"]}
        self.images = {int(img["id"]): img for img in instances["images"]}
        self.refs = [ref for ref in refs if self._split_match(ref.get("split", ""), split)]
        self.ref_ids = [int(ref["ref_id"]) for ref in self.refs]

        local_path = "pretrained_weights/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41"
        if not os.path.isdir(local_path):
            local_path = os.path.join(os.getcwd(), "clip")
        if not os.path.isdir(local_path):
            local_path = os.path.join(os.getcwd(), "models--openai--clip-vit-base-patch32")
        tokenizer_path = getattr(args, "clip_tokenizer", local_path)
        self.tokenizer = load_clip_tokenizer(tokenizer_path)

        self.input_ids = []
        self.attention_masks = []
        for ref in self.refs:
            sentences_for_ref = []
            attentions_for_ref = []
            for sentence in ref["sentences"]:
                sentence_raw = sentence.get("raw", sentence.get("sent", ""))
                padded_input_ids = [0] * self.max_tokens
                attention_mask = [0] * self.max_tokens

                inputs = self.tokenizer(sentence_raw, return_tensors="pt", truncation=True)
                input_ids = inputs["input_ids"].squeeze()
                if input_ids.dim() == 0:
                    input_ids = [input_ids.item()]
                else:
                    input_ids = input_ids.tolist()
                input_ids = input_ids[:self.max_tokens]

                padded_input_ids[:len(input_ids)] = input_ids
                attention_mask[:len(input_ids)] = [1] * len(input_ids)

                sentences_for_ref.append(torch.tensor(padded_input_ids).unsqueeze(0))
                attentions_for_ref.append(torch.tensor(attention_mask).unsqueeze(0))

            self.input_ids.append(sentences_for_ref)
            self.attention_masks.append(attentions_for_ref)

    @staticmethod
    def _split_match(ref_split, split):
        ref_split = str(ref_split).lower()
        split = str(split).lower()
        if split == "":
            return True
        if split == "test":
            return "test" in ref_split
        return ref_split == split

    def get_classes(self):
        return self.classes

    def __len__(self):
        return len(self.refs)

    def _scale_prompt(self, values, image_info):
        img_size = self.requested_img_size
        if img_size is None:
            return values
        sx = float(img_size) / float(image_info["width"])
        sy = float(img_size) / float(image_info["height"])
        if len(values) == 2:
            return [values[0] * sx, values[1] * sy]
        if len(values) == 4:
            return [values[0] * sx, values[1] * sy, values[2] * sx, values[3] * sy]
        return values

    def __getitem__(self, index):
        ref = self.refs[index]
        image_id = int(ref["image_id"])
        image_info = self.images[image_id]
        ann = self.annotations[image_id]

        img = Image.open(os.path.join(self.image_dir, image_info["file_name"])).convert("RGB")
        target = _mask_to_pil(decode_segmentation(ann["segmentation"]))

        prompt_type = ann["prompt_type"]
        box_values = ann.get("prompt_bbox", ann["bbox"])
        box_prompt = torch.FloatTensor(self._scale_prompt([float(v) for v in box_values], image_info))

        point_prompt = None
        if prompt_type == "point_prompt":
            point_prompt = torch.FloatTensor(self._scale_prompt([float(v) for v in ann["prompt_point"]], image_info))

        circle_prompt = None
        if prompt_type == "circle_prompt":
            circle_prompt = _mask_to_pil(decode_segmentation(ann["prompt_segmentation"]))

        line_prompt = None
        if prompt_type == "line_prompt":
            line_prompt = _mask_to_pil(decode_segmentation(ann["prompt_segmentation"]))

        if self.eval_mode:
            embedding = []
            att = []
            for s in range(len(self.input_ids[index])):
                embedding.append(self.input_ids[index][s].unsqueeze(-1))
                att.append(self.attention_masks[index][s].unsqueeze(-1))
            tensor_embeddings = torch.cat(embedding, dim=-1)
            attention_mask = torch.cat(att, dim=-1)
        else:
            choice_sent = np.random.choice(len(self.input_ids[index]))
            tensor_embeddings = self.input_ids[index][choice_sent]
            attention_mask = self.attention_masks[index][choice_sent]

        if self.image_transforms is not None:
            if circle_prompt is not None:
                _, circle_prompt = self.image_transforms(img, circle_prompt)
            if line_prompt is not None:
                _, line_prompt = self.image_transforms(img, line_prompt)
            img, target = self.image_transforms(img, target)

        return (
            img,
            target,
            tensor_embeddings,
            attention_mask,
            prompt_type,
            point_prompt,
            box_prompt,
            circle_prompt,
            line_prompt,
        )
