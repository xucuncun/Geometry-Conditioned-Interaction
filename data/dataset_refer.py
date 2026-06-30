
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
import pandas as pd


# from bert.tokenization_bert import BertTokenizer
from transformers import CLIPTokenizer

import h5py
from refer.refer import REFER

from args import get_parser






def load_csv(csv_path, kong_zhi=None):
    # 替换为你的 CSV 文件路径

    # 正确读取 CSV（逗号分隔）
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    df.columns = df.columns.str.strip()  # 去除列名前后空格（防止误差）

    # 转为字典列表
    data_as_dicts = df.to_dict(orient='records')

    # 获取最大ID，创建合适长度的列表
    max_id = df['ID'].max()
    indexed_list = [kong_zhi] * (max_id + 1)

    # 将每一项根据 ID 放到对应位置
    for item in data_as_dicts:
        indexed_list[item['ID']] = item
    return indexed_list

csv_path = 'refer/data/images/rrsisd/sentences_split.csv'
csv_list = load_csv(csv_path)





# Dataset configuration initialization
parser = get_parser()
args = parser.parse_args()


def add_random_boxes(img, min_num=20, max_num=60, size=32):
    h,w = size, size
    img = np.asarray(img).copy()
    img_size = img.shape[1]
    boxes = []
    num = random.randint(min_num, max_num)
    for k in range(num):
        y, x = random.randint(0, img_size-w), random.randint(0, img_size-h)
        img[y:y+h, x: x+w] = 0
        boxes. append((x,y,h,w) )
    img = Image.fromarray(img.astype('uint8'), 'RGB')
    return img


class ReferDataset(data.Dataset):

    def __init__(self,
                 args,
                 image_transforms=None,
                 target_transforms=None,
                 split='train',
                 eval_mode=False):

        self.classes = []
        self.image_transforms = image_transforms
        self.target_transform = target_transforms
        self.split = split
        self.refer = REFER(args.refer_data_root, args.dataset, args.splitBy)

        self.max_tokens = 28
        self.voc_max_tokens = 4

        ref_ids = self.refer.getRefIds(split=self.split)
        img_ids = self.refer.getImgIds(ref_ids)

        num_images_to_mask = int(len(ref_ids) * 0.2)
        self.images_to_mask = random.sample(ref_ids, num_images_to_mask)

        all_imgs = self.refer.Imgs
        self.imgs = list(all_imgs[i] for i in img_ids)
        self.ref_ids = ref_ids

        self.csv_list = csv_list
        # self.tokenizer = BertTokenizer.from_pretrained(args.bert_tokenizer)

        local_path = "pretrained_weights/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41"
        self.tokenizer = CLIPTokenizer.from_pretrained(local_path)

        self.eval_mode = eval_mode
        # if we are testing on a dataset, test all sentences of an object;
        # o/w, we are validating during training, randomly sample one sentence for efficiency

    def get_classes(self):
        return self.classes

    def __len__(self):
        return len(self.ref_ids)

    def __getitem__(self, index):
        this_ref_id = self.ref_ids[index]
        this_img_id = self.refer.getImgIds(this_ref_id)
        this_img = self.refer.Imgs[this_img_id[0]]

        multidim_info = self.csv_list[this_ref_id]
        the_id = multidim_info['ID']

        # 加载数据
        load_path = f"clip-vip14/rrsisd/{multidim_info['ID']}"
        data = torch.load(load_path)

        # 取出各个变量
        embedding_rev = data['embedding_rev']
        attentions_rev = data['attentions_rev']
        embedding_sub = data['embedding_sub']
        attentions_sub = data['attentions_sub']
        embedding_ref = data['Dir_ref']['batch_sen']
        attentions_ref = data['Dir_ref']['batch_att']
        multidim_information = data['multidim_information']

        img = Image.open(os.path.join(self.refer.IMAGE_DIR, this_img['file_name']))
        if self.split == 'train' and this_ref_id in self.images_to_mask:
            img = add_random_boxes(img)

        ref = self.refer.loadRefs(this_ref_id)

        ref_mask = np.array(self.refer.getMask(ref[0])['mask'])
        annot = np.zeros(ref_mask.shape)
        annot[ref_mask == 1] = 1

        annot = Image.fromarray(annot.astype(np.uint8), mode="P")

        if self.image_transforms is not None:
            # resize, from PIL to tensor, and mean and std normalization
            img, target = self.image_transforms(img, annot)


        return img, target, embedding_rev, attentions_rev, embedding_sub, attentions_sub, embedding_ref, attentions_ref, multidim_information
