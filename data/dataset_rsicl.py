import os
import sys
import torch.utils.data as data
import torch
from torchvision import transforms
from torch.autograd import Variable
import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF
import random

from bert.tokenization_bert import BertTokenizer

import h5py
from refer.refer import REFER
import pickle
import cv2

#
data_root = os.getcwd()
# data_root = '/data/test02/Appear/ICLRS'

def build_img_prompt_batches(setname):
    img_dir = f'{data_root}/data/RsIcl/JPEGImages/'
    mask_dir = f'{data_root}/data/RsIcl/mask/'
    if setname == 'train':
        setfile = 'train.txt'
    if setname == 'val':
        setfile = 'val.txt'
    if setname == 'test':
        setfile = 'test.txt'

    tf = f'{data_root}/data/RsIcl/img_prompt/'+setfile
    all_imgs = []
    all_mask = []
    all_imgs_prompt = []
    all_mask_prompt = []
    all_identity = []
    all_ar = []
    all_cov = []

    with open(tf,'r') as rf:
        rlines = rf.readlines()
        for idx,line in enumerate(rlines):
            lsplit = line.split(' ')
            if True:
                img_name = img_dir + lsplit[0] + '.jpg'
                mask_name = mask_dir + lsplit[0] + '.jpg'
                img_prompt_name = img_dir + lsplit[1].strip() + '.jpg'
                mask_prompt_name = mask_dir + lsplit[1].strip() + '.jpg'

                all_imgs.append(img_name)
                all_mask.append(mask_name)
                all_imgs_prompt.append(img_prompt_name)
                all_mask_prompt.append(mask_prompt_name)
                all_identity.append(lsplit[0])
                all_ar.append(float(lsplit[-2]))
                all_cov.append(float(lsplit[-1]))

    return all_imgs, all_mask, all_imgs_prompt, all_mask_prompt, all_identity, all_ar, all_cov

def build_point_prompt_batches(setname, img_height, img_width):
    img_dir = f'{data_root}/data/RsIcl/JPEGImages/'
    mask_dir = f'{data_root}/data/RsIcl/mask/'
    if setname == 'train':
        setfile = 'train.txt'
    if setname == 'val':
        setfile = 'val.txt'
    if setname == 'test':
        setfile = 'test.txt'

    tf = f'{data_root}/data/RsIcl/point_prompt/'+setfile
    all_imgs = []
    all_mask = []
    all_identity = []
    all_positive_point_prompt = []
    all_negative_point_prompt = []
    all_ar = []
    all_cov = []

    scale_x = float(img_height) / float(800)
    scale_y = float(img_width) / float(800)

    with open(tf,'r') as rf:
        rlines = rf.readlines()
        for idx,line in enumerate(rlines):
            lsplit = line.split(' ')
            positive_point_prompt = []
            negative_point_prompt = []
            if True:
                img_name = img_dir + lsplit[0] + '.jpg'
                mask_name = mask_dir + lsplit[0] + '.jpg'
                for number in range(int((len(lsplit) - 2) / 2)):
                    if number < 5:
                        positive_point_x = float(lsplit[number * 2 + 1]) * scale_x
                        positive_point_y = float(lsplit[number * 2 + 2].rstrip(',').rstrip(';')) * scale_y
                        positive_point_prompt.append([positive_point_x, positive_point_y])
                    else:
                        negative_point_x = float(lsplit[number * 2 + 1]) * scale_x
                        negative_point_y = float(lsplit[number * 2 + 2].rstrip(',')) * scale_y
                        negative_point_prompt.append([negative_point_x, negative_point_y])
                all_identity.append(lsplit[0])
                del (lsplit[0])

                all_imgs.append(img_name)
                all_mask.append(mask_name)
                all_positive_point_prompt.append(torch.FloatTensor(positive_point_prompt))
                all_negative_point_prompt.append(torch.FloatTensor(negative_point_prompt))
                all_ar.append(float(lsplit[-2]))
                all_cov.append(float(lsplit[-1]))

    return all_imgs, all_mask, all_positive_point_prompt, all_negative_point_prompt, all_identity, all_ar, all_cov

def build_box_prompt_batches(setname, img_height, img_width):
    img_dir = f'{data_root}/data/RsIcl/JPEGImages/'
    mask_dir = f'{data_root}/data/RsIcl/mask/'
    if setname == 'train':
        setfile = 'train.txt'
    if setname == 'val':
        setfile = 'val.txt'
    if setname == 'test':
        setfile = 'test.txt'

    tf = f'{data_root}/data/RsIcl/box_prompt/'+setfile
    all_imgs = []
    all_mask = []
    all_identity = []
    all_box_prompt = []
    all_ar = []
    all_cov = []

    scale_x = float(img_height) / float(800)
    scale_y = float(img_width) / float(800)

    with open(tf,'r') as rf:
        rlines = rf.readlines()
        for idx,line in enumerate(rlines):
            lsplit = line.split(' ')
            if True:
                img_name = img_dir + lsplit[0] + '.jpg'
                mask_name = mask_dir + lsplit[0] + '.jpg'
                box_prompt = [float(lsplit[1].rstrip(',')) * scale_x, float(lsplit[2].rstrip(',')) * scale_y,
                              float(lsplit[3].rstrip(',')) * scale_x, float(lsplit[4]) * scale_y]
                all_identity.append(lsplit[0])
                del (lsplit[0])

                all_imgs.append(img_name)
                all_mask.append(mask_name)
                all_box_prompt.append(torch.FloatTensor(box_prompt))
                all_ar.append(float(lsplit[-2]))
                all_cov.append(float(lsplit[-1]))

    return all_imgs, all_mask, all_box_prompt, all_identity, all_ar, all_cov

def build_line_prompt_batches(setname):
    img_dir = f'{data_root}/data/RsIcl/JPEGImages/'
    mask_dir = f'{data_root}/data/RsIcl/mask/'
    prompt_dir = f'{data_root}/data/RsIcl/line_prompt/mask/'
    if setname == 'train':
        setfile = 'train.txt'
    if setname == 'val':
        setfile = 'val.txt'
    if setname == 'test':
        setfile = 'test.txt'

    tf = f'{data_root}/data/RsIcl/line_prompt/'+setfile
    all_imgs = []
    all_mask = []
    all_line_point = []
    all_identity = []
    all_ar = []
    all_cov = []

    with open(tf,'r') as rf:
        rlines = rf.readlines()
        for idx,line in enumerate(rlines):
            lsplit = line.split(' ')
            if True:
                img_name = img_dir + lsplit[0].rstrip('\n') + '.jpg'
                mask_name = mask_dir + lsplit[0].rstrip('\n') + '.jpg'
                prompt_name = prompt_dir + lsplit[0].rstrip('\n') + '.jpg'
                all_identity.append(lsplit[0])
                del (lsplit[0])

                all_imgs.append(img_name)
                all_mask.append(mask_name)
                all_line_point.append(prompt_name)
                all_ar.append(float(lsplit[-2]))
                all_cov.append(float(lsplit[-1]))

    return all_imgs, all_mask, all_line_point, all_identity, all_ar, all_cov

def build_circle_prompt_batches(setname):
    img_dir = f'{data_root}/data/RsIcl/JPEGImages/'
    mask_dir = f'{data_root}/data/RsIcl/mask/'
    prompt_dir = f'{data_root}/data/RsIcl/circle_prompt/mask/'
    if setname == 'train':
        setfile = 'train.txt'
    if setname == 'val':
        setfile = 'val.txt'
    if setname == 'test':
        setfile = 'test.txt'

    tf = f'{data_root}/data/RsIcl/circle_prompt/'+setfile
    all_imgs = []
    all_mask = []
    all_circle_point = []
    all_identity = []
    all_ar = []
    all_cov = []

    with open(tf,'r') as rf:
        rlines = rf.readlines()
        for idx,line in enumerate(rlines):
            lsplit = line.split(' ')
            if True:
                img_name = img_dir + lsplit[0].rstrip('\n') + '.jpg'
                mask_name = mask_dir + lsplit[0].rstrip('\n') + '.jpg'
                prompt_name = prompt_dir + lsplit[0].rstrip('\n') + '.jpg'
                all_identity.append(lsplit[0])
                del (lsplit[0])

                all_imgs.append(img_name)
                all_mask.append(mask_name)
                all_circle_point.append(prompt_name)
                all_ar.append(float(lsplit[-2]))
                all_cov.append(float(lsplit[-1]))

    return all_imgs, all_mask, all_circle_point, all_identity, all_ar, all_cov


def build_text_prompt_batches(setname):
    img_dir = f'{data_root}/data/RsIcl/JPEGImages/'
    mask_dir = f'{data_root}/data/RsIcl/mask/'
    if setname == 'train':
        setfile = 'train.txt'
    if setname == 'val':
        setfile = 'val.txt'
    if setname == 'test':
        setfile = 'test.txt'

    tf = f'{data_root}/data/RsIcl/text_prompt/'+setfile
    all_imgs = []
    all_mask = []
    all_sentences = []
    all_identity = []
    all_ar = []
    all_cov = []

    with open(tf,'r') as rf:
        rlines = rf.readlines()
        for idx,line in enumerate(rlines):
            lsplit = line.split(' ')
            if True:
                img_name = img_dir + lsplit[0] + '.jpg'
                mask_name = mask_dir + lsplit[0] + '.jpg'
                all_identity.append(lsplit[0])

                del (lsplit[0])
                sentence_lsplit = lsplit[:-2]
                sentence = ' '.join(sentence_lsplit)

                all_imgs.append(img_name)
                all_mask.append(mask_name)
                all_sentences.append(sentence)
                all_ar.append(float(lsplit[-2]))
                all_cov.append(float(lsplit[-1]))

    return all_imgs, all_mask, all_sentences, all_identity, all_ar, all_cov


class RSICL_Dataset(data.Dataset):

    def __init__(self,
                 args,
                 image_transforms=None,
                 target_transforms=None,
                 split='train',
                 prompt_type='text_prompt',
                 eval_mode=False):

        self.classes = []
        self.image_transforms = image_transforms
        self.target_transform = target_transforms
        self.split = split
        self.max_tokens = 20
        self.prompt_type = prompt_type


        self.imgs_prompt = None
        self.mask_prompt = None
        self.positive_point_prompt = None
        self.negative_point_prompt = None
        self.box_prompt = None
        self.line_prompt = None
        self.circle_prompt = None
        self.sentences = None

        if self.prompt_type == 'img_prompt':
            pass
            all_imgs, all_mask, all_imgs_prompt, all_mask_prompt, all_identity, all_ar, all_cov = build_img_prompt_batches(self.split)
            self.imgs_prompt = all_imgs_prompt
            self.mask_prompt = all_mask_prompt
            print(f"{self.prompt_type} - {self.split} Dataset Loaded.")
        elif self.prompt_type == 'point_prompt':
            all_imgs, all_mask, all_positive_point_prompt, all_negative_point_prompt, all_identity, all_ar, all_cov = build_point_prompt_batches(self.split, args.img_size, args.img_size)
            self.positive_point_prompt = all_positive_point_prompt
            self.negative_point_prompt = all_negative_point_prompt
            print(f"{self.prompt_type} - {self.split} Dataset Loaded.")
        elif self.prompt_type == 'box_prompt':
            all_imgs, all_mask, all_box_prompt, all_identity, all_ar, all_cov = build_box_prompt_batches(self.split, args.img_size, args.img_size)
            self.box_prompt = all_box_prompt
            print(f"{self.prompt_type} - {self.split} Dataset Loaded.")
        elif self.prompt_type == 'line_prompt':
            all_imgs, all_mask, all_line_prompt, all_identity, all_ar, all_cov = build_line_prompt_batches(self.split)
            self.line_prompt = all_line_prompt
            print(f"{self.prompt_type} - {self.split} Dataset Loaded.")
        elif self.prompt_type == 'circle_prompt':
            all_imgs, all_mask, all_circle_prompt, all_identity, all_ar, all_cov = build_circle_prompt_batches(self.split)
            self.circle_prompt = all_circle_prompt
            print(f"{self.prompt_type} - {self.split} Dataset Loaded.")
        elif self.prompt_type == 'text_prompt':
            pass
            all_imgs, all_mask, all_sentences, all_identity, all_ar, all_cov = build_text_prompt_batches(self.split)
            self.sentences = all_sentences
            self.input_ids = []
            self.attention_masks = []
            self.tokenizer = BertTokenizer.from_pretrained(args.bert_tokenizer)

            for r in range(len(self.sentences)):
                img_sentences = [self.sentences[r]]
                sentences_for_ref = []
                attentions_for_ref = []

                for i, el in enumerate(img_sentences):
                    sentence_raw = el
                    attention_mask = [0] * self.max_tokens
                    padded_input_ids = [0] * self.max_tokens

                    input_ids = self.tokenizer.encode(text=sentence_raw, add_special_tokens=True)

                    # truncation of tokens
                    input_ids = input_ids[:self.max_tokens]

                    padded_input_ids[:len(input_ids)] = input_ids
                    attention_mask[:len(input_ids)] = [1] * len(input_ids)

                    sentences_for_ref.append(torch.tensor(padded_input_ids).unsqueeze(0))
                    attentions_for_ref.append(torch.tensor(attention_mask).unsqueeze(0))

                self.input_ids.append(sentences_for_ref)
                self.attention_masks.append(attentions_for_ref)
            print(f"{self.prompt_type} - {self.split} Dataset Loaded.")
        else:
            raise ValueError(f"不支持的prompt_type: {self.prompt_type}")

        self.imgs = all_imgs
        self.mask = all_mask
        self.all_identity = all_identity
        self.eval_mode = eval_mode
        self.all_ar = all_ar
        self.all_cov = all_cov

    def get_classes(self):
        return self.classes

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, index):

        identity = str(self.all_identity[index])
        this_img = self.imgs[index]
        img = Image.open(this_img).convert("RGB")
        mask = cv2.imread(self.mask[index],2)

        mask = np.array(mask) > 50
        annot = np.zeros(mask.shape)
        annot[mask == 1] = 1
        annot = Image.fromarray(annot.astype(np.uint8), mode="P")

        ar = self.all_ar[index]
        cov = self.all_cov[index]



        if self.prompt_type == "img_prompt":
            this_img_prompt = self.imgs_prompt[index]
            img_prompt = Image.open(this_img_prompt).convert("RGB")

            mask_prompt = cv2.imread(self.mask_prompt[index],2)
            mask_prompt = np.array(mask_prompt) > 50
            annot_prompt = np.zeros(mask_prompt.shape)
            annot_prompt[mask_prompt == 1] = 1
            annot_prompt = Image.fromarray(annot_prompt.astype(np.uint8), mode="P")

            if self.image_transforms is not None:
                img, mask = self.image_transforms(img, annot)
            if self.image_transforms is not None:
                img_prompt, mask_prompt = self.image_transforms(img_prompt, annot_prompt)
            return img, mask, img_prompt, mask_prompt, identity, ar, cov

        elif self.prompt_type == "point_prompt":
            this_positive_point_prompt = self.positive_point_prompt[index]
            this_negative_point_prompt = self.negative_point_prompt[index]
            if self.image_transforms is not None:
                img, mask = self.image_transforms(img, annot)
            return img, mask, this_positive_point_prompt, this_negative_point_prompt, identity, ar, cov

        elif self.prompt_type == "box_prompt":
            this_box_prompt = self.box_prompt[index]
            if self.image_transforms is not None:
                img, mask = self.image_transforms(img, annot)
            return img, mask, this_box_prompt, identity, ar, cov

        elif self.prompt_type == "line_prompt":
            mask_prompt = cv2.imread(self.line_prompt[index],2)
            mask_prompt = np.array(mask_prompt) > 50
            annot_prompt = np.zeros(mask_prompt.shape)
            annot_prompt[mask_prompt == 1] = 1
            annot_prompt = Image.fromarray(annot_prompt.astype(np.uint8), mode="P")

            if self.image_transforms is not None:
                _, annot_prompt = self.image_transforms(img, annot_prompt)
                img, mask = self.image_transforms(img, annot)
            return img, mask, annot_prompt, identity, ar, cov

        elif self.prompt_type == "circle_prompt":
            mask_prompt = cv2.imread(self.circle_prompt[index],2)
            mask_prompt = np.array(mask_prompt) > 50
            annot_prompt = np.zeros(mask_prompt.shape)
            annot_prompt[mask_prompt == 1] = 1
            annot_prompt = Image.fromarray(annot_prompt.astype(np.uint8), mode="P")

            if self.image_transforms is not None:
                _, annot_prompt = self.image_transforms(img, annot_prompt)
                img, mask = self.image_transforms(img, annot)
            return img, mask, annot_prompt, identity, ar, cov

        elif self.prompt_type == "text_prompt":
            if self.eval_mode:
                embedding = []
                att = []
                for s in range(len(self.input_ids[index])):
                    e = self.input_ids[index][s]
                    a = self.attention_masks[index][s]
                    embedding.append(e.unsqueeze(-1))
                    att.append(a.unsqueeze(-1))

                tensor_embeddings = torch.cat(embedding, dim=-1)
                attention_mask = torch.cat(att, dim=-1)
            else:
                choice_sent = np.random.choice(len(self.input_ids[index]))
                tensor_embeddings = self.input_ids[index][choice_sent]
                attention_mask = self.attention_masks[index][choice_sent]

            if self.image_transforms is not None:
                img, mask = self.image_transforms(img, annot)

            return img, mask, tensor_embeddings, attention_mask, identity, ar, cov
