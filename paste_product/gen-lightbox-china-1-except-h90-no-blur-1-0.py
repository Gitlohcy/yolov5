#!/usr/bin/env python
# coding: utf-8

# In[1]:
'''this notebook will generate dataset with following settings
- no motion blur
- 1 to 3 product per image 
- initial batch resize (0.6 - 1.0)
- dropout 0%
- motion_blur 0%
'''

# In[4]:

from pathlib import Path
import sys

ROOT = Path.home() / 'yolov5'
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# In[5]:

from typing import List
from utils.yolo_utils.general import *
import utils.yolo_utils.file_util as fu
import utils.yolo_utils.plot_util as pu

# In[11]:

np.random.seed(12346)

project_dir = ROOT

fi_path = Path('/mnt/disks/lightbox_china_train')  #front images
train_bi_path = project_dir / 'datasets' / 'coco128' / 'images' / 'train2017'
len(train_bi_path.ls()), fi_path.ls()

# In[4]:
'''create img txt'''
# fu.f_writelines(train_bi_path.ls(), './train_bi_img.txt')

# In[12]:

from utils.paste_product import PasteProduct
from utils.paste_product import create_paste_instance

# In[36]:


def weighted_sample_values_count(num, df, field, weights_col, frac=0.5):
    def sample_counts(df, n, fraction=False):
        if fraction:
            return df.sample(
                frac=n,
                weights=weights_col)[field].value_counts().sort_index()
        else:
            return df.sample(
                n, weights=weights_col)[field].value_counts().sort_index()

    #if n_sample >= num: ??
    samples_dist = sample_counts(df, frac, fraction=True)
    n_sample = samples_dist.values.sum()
    if n_sample >= num:
        print(
            'warning: num of sample required is lower than fraction, sampled class might be imbalanced'
        )
        samples_dist = sample_counts(df, num, fraction=False)
    else:
        loop = (num // n_sample) - 1
        rmd = num % n_sample

        for _ in range(loop):
            samples_dist += sample_counts(df, frac, fraction=True)
        samples_dist += sample_counts(df, rmd, fraction=False)

    if np.isnan(samples_dist.values.sum()):
        print(f"rmd:  {rmd}")
        print(f"num:  {num}")

    print('total_sample: ', samples_dist.values.sum())
    return samples_dist


# In[37]:


def values_count(df, field=None):
    if field:
        return df[field].value_counts().sort_index()

    return df.value_counts().sort_index()


def map_weight_dict(field, weight_dict):
    return weight_dict.get(field, 0)


# In[38]:


def weighted_sample_value_counts(total, bs, df, field, weights_col):
    print(f"total:  {total}")
    print(f"bs:  {bs}")

    def sampling(bs):
        return df.sample(bs, weights=weights_col)[field]

    if bs > total:
        raise ValueError('batch size cant be smaller than total samples')

    rmd = total % bs
    rmd_batch = 1 if rmd > 0 else 0
    batches = (total // bs) - 1 + rmd_batch

    sample_df = sampling(bs)
    for i in range(batches - 1):
        sample_df = pd.concat([sample_df, sampling(bs)])

    last_bs = rmd if rmd_batch else bs
    sample_df = pd.concat([sample_df, sampling(last_bs)])

    print(f"len(sample_df):  {len(sample_df)}")

    return sample_df.value_counts().sort_index()


def plt_bar_dist(dist, title=None):
    fig, ax = plt.subplots()

    if isinstance(dist, pd.Series):
        ax.bar(dist.index, dist.values)
    elif isinstance(dist, dict):
        ax.bar(dist.keys(), dist.values())

    if title:
        ax.set_title(title)


# # PasteWeighted class

# In[ ]:

# ## get img df

# In[25]:

# In[29]:

# # setup weighted sampling

# In[35]:

import matplotlib.pyplot as plt
import re


def set_angle_weights(img_df):
    def find_angle(fname):
        return re.findall(r'(\w+)(?:__)', fname)[0]

    img_df['angles'] = img_df['file_name'].apply(find_angle)
    print(' angles list:', img_df['angles'].unique())

    angle_weights = {
        't45': 1,
        'tb45': 1,
        't90': 0,
        'tb90': 0,
        'h45': 1,
        'hb45': 1
    }

    img_df['angles_weight'] = img_df['angles'].apply(
        lambda x: map_weight_dict(x, angle_weights))
    return img_df[['file_name', 'id', 'angles', 'angles_weight']]


# set_angle_weights(train_img_df)

# In[34]:


def cat_and_img_ids(img_df, ann_df):
    return pd.merge(img_df, ann_df, left_on='id',
                    right_on='image_id')[['category_id', 'image_id']]


def balance_weight(values_count: pd.Series, sigma=1):
    '''balance the img to be chosen by inversing the distribution of categories occurance'''
    def mean_normalize(a):
        return (a - a.mean()) / a.std()

    def min_max_normalize(a):
        return (a - a.min()) / (a.max() - a.min())

    def normalize(a):
        try:
            normed_a = min_max_normalize(a)

        except ZeroDivisionError:
            normed_a = mean_normalize(a)
            normed_a = normed_a + abs(normed_a.min())

        return normed_a

    inverse_deviation = -(values_count.values - values_count.values.mean())
    #     max_deviation = cat_dist.values - cat_dist.values.max()
    return dict(zip(values_count.index, 
                normalize(inverse_deviation) + sigma))


# In[33]:


def cat_and_angle_weight(cat_and_img_df, img_df_with_angle_weight):
    def merge_weight(row):
        return row['angles_weight'] * row['cat_weight']

    img_cat_angle_df = pd.merge(cat_and_img_df,
                                img_df_with_angle_weight,
                                left_on='image_id',
                                right_on='id')[[
                                    'image_id', 'category_id', 'angles',
                                    'angles_weight', 'cat_weight'
                                ]]
    img_cat_angle_df['sample_weight'] = img_cat_angle_df.apply(merge_weight,
                                                               axis=1)
    return img_cat_angle_df


def get_batch_img_ids(self, n, by="ann"):
    options = ["ann", "image"]

    if by == "ann":
        return self.anns_df["image_id"].sample(n)
    elif by == "image":
        return self.img_cat_angle_df.sample(
            n, weights='sample_weight')['image_id']
#         return self.coco_df["images"].sample(n, weights='angles_sample_weight')['id']
    else:
        raise ValueError(f"only {options} allowed")


# In[39]:

import re


class PasteWeightedProduct(PasteProduct):
    def __init__(self,
                 hyp_dict,
                 coco_path,
                 back_img_path=None,
                 front_img_path=None,
                 cls_names: List[str] = None):
        super().__init__(hyp_dict, coco_path, back_img_path, front_img_path,
                         cls_names)

        self.set_angle_weights()
        self.set_img_cat_angle_df()

    def set_angle_weights(self):
        def find_angle(fname):
            return re.findall(r'(\w+)(?:__)', fname)[0]

        self.coco_df['images']['angles'] = self.coco_df['images'][
            'file_name'].apply(find_angle)
        print(' angles list:', self.coco_df['images']['angles'].unique())

        angle_weights = {
            't45': 1,
            'tb45': 1,
            't90': 0,
            'tb90': 0,
            'h45': 1,
            'hb45': 1
        }

        self.coco_df['images']['angles_weight'] = self.coco_df['images'][
            'angles'].apply(lambda x: map_weight_dict(x, angle_weights))

    def set_img_cat_angle_df(self):
        cat_and_img_df = cat_and_img_ids(self.coco_df['images'],
                                         self.coco_df['annotations'])
        cat_dist = values_count(cat_and_img_df, field='category_id')
        cat_weight = balance_weight(cat_dist, sigma=2)
        plt_bar_dist(cat_weight, 'cat weight')

        cat_and_img_df['cat_weight'] = cat_and_img_df['category_id'].apply(
            lambda x: map_weight_dict(x, cat_weight))
        self.img_cat_angle_df = cat_and_angle_weight(cat_and_img_df,
                                                     self.coco_df['images'])

    def get_batch_img_ids(self, n, by="ann"):
        options = ["ann", "image"]

        if by == "ann":
            return self.anns_df["image_id"].sample(n)
        elif by == "image":
            return self.img_cat_angle_df.sample(
                n, weights='sample_weight')['image_id']

    #         return self.coco_df["images"].sample(n, weights='angles_sample_weight')['id']
        else:
            raise ValueError(f"only {options} allowed")

    def plot_weight_sample_value_counts(self):
        plt_bar_dist(weighted_sample_value_counts(20000, 5,
                                                  self.img_cat_angle_df,
                                                  'angles', 'sample_weight'),
                     title='weigthed angles sample')

        plt_bar_dist(weighted_sample_value_counts(20000, 5,
                                                  self.img_cat_angle_df,
                                                  'category_id',
                                                  'sample_weight'),
                     title='weigthed categories sample')


def create_paste_instance(paste_data_yaml, paste_hyp_yaml, cache="front"):

    with open(str(paste_data_yaml)) as f:
        paste_data_dict = yaml.load(f, Loader=yaml.SafeLoader)
    with open(str(paste_hyp_yaml)) as f:
        paste_hyp_dict = yaml.load(f, Loader=yaml.SafeLoader)

    # input
    back_img_path = (Path(paste_data_dict["back_img"])
                     if "back_img" in paste_data_dict else None)

    front_img_path = Path(paste_data_dict["front_img"])
    coco_path = Path(paste_data_dict["coco_path"])

    if not (front_img_path.is_file() or front_img_path.is_dir()):
        raise ValueError("front_img_path is no a valid file or directory path")

    if not coco_path.is_file() or coco_path.suffix != ".json":
        raise ValueError("coco_path is no a valid json file")

    paste_p = PasteWeightedProduct(
        paste_hyp_dict,
        coco_path,
        front_img_path=front_img_path,
        back_img_path=back_img_path,
    )
    if cache in ["front", "back"]:
        paste_p.cache_imgs(cache)

    return paste_p


paste_data_yaml = ROOT / 'paste_product' / 'train_data.yaml'
paste_hyp_yaml = ROOT / 'paste_product' / 'train_hyp.yaml'
paste_train = create_paste_instance(paste_data_yaml,
                                    paste_hyp_yaml,
                                    cache=None)

corrupted_imgs = [
    'h45__wangwang_coco_orange/0000028.jpg',
    'h45__wangwang_coco_orange/0000029.jpg',
    'h45__wangwang_coco_orange/0000030.jpg'
]

paste_train.filter_front_img(corrupted_imgs)

# # gen and save images

# In[17]:

(project_dir / 'datasets').ls()

# In[31]:

# boxx.show([img for img, bbox in pp_train.gen_back_img(n)])

# In[18]:

gen_path = project_dir / 'datasets' / 'gen'

# train
train_path = gen_path / 'train'
train_path.mkdir(parents=True, exist_ok=True)
paste_train.gen_then_save(5, train_path / 'images', train_path / 'labels')

# val
# val_path = gen_path/'val'
# pp_val.gen_then_save(4000, val_path/'images', val_path/'labels')

# In[19]:

# train_img_paths = pd.Series((train_path/'images').ls())
# n = 5

# print('train_imgs:')

# pu.show_batch(
#     [imageio.imread(p) for p in train_img_paths.sample(n)]
# )

# In[22]:

# val_img_paths = pd.Series((val_path/'images').ls())
# n = 6

# print('val_imgs:')
# pu.show_batch(
#     [imageio.imread(p) for p in val_img_paths.sample(n)]
# )

# In[23]:
