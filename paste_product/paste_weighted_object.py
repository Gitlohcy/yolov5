from pathlib import Path
import sys

ROOT = Path.home() / 'yolov5'
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from typing import List
from utils.paste_product import PasteOnLabeledImage
from utils.paste_product import create_paste_instance
from utils.yolo_utils.general import flat
import utils.yolo_utils.file_util as fu
import utils.yolo_utils.plot_util as pu
import re
import pandas as pd
import matplotlib.pyplot as plt
import yaml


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



def values_count(df, field=None):
    if field:
        return df[field].value_counts().sort_index()

    return df.value_counts().sort_index()


def map_weight_dict(field, weight_dict):
    return weight_dict.get(field, 0)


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





class PasteWeightedProduct(PasteOnLabeledImage):

    def __init__(self,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.has_sample_weight = False
         #---to delete---
        self.set_weighted_img_df()
        # self.filter_front_img(corrupted_imgs)
        # self.set_angle_weights()
        # self.plot_weight_sample_value_counts(20000, 3, self.weighted_img_df, 'category_id' title='before set cat weight')
        # self.set_cat_weights(cat_ids=list(range(13)), excluded_cat_id_weight={-1: 0.5})
        # self.plot_category_sample(title='after set cat weight')
        # self.set_sample_weight()

    def set_weighted_img_df(self):
        self.weighted_img_df = self.coco_df['images'].copy()
        # self.set_angle_weights()
        # self.set_cat_weights()

    def set_angle_weights(self):
        def find_angle(fname):
            angle_str = re.findall(r'(\w+)(?:__)', fname)
            if len(angle_str):
                return angle_str[0]
            return 'not_found'

        self.weighted_img_df['angles'] = self.weighted_img_df[
            'file_name'].apply(find_angle)
        print(' angles list:', self.weighted_img_df['angles'].unique())

        angle_weights = {
            't45': 1,
            'tb45': 1,
            't90': 0,
            'tb90': 0,
            'h45': 1,
            'hb45': 1,
            'not_found': 1
        }

        self.weighted_img_df['angles_weight'] = self.weighted_img_df[
            'angles'].apply(lambda x: map_weight_dict(x, angle_weights))

    def set_cat_weights(self, cat_ids:List = None, excluded_cat_id_weight: dict= None, show_sample=True):
        '''
        set the category_ids weight with class balancing, the excluded class weight can be explicitly map with dictionary `excluded_cat_id_weight`
        Args:
            cat_ids: List[int] (optional)
                the list of category id to be included for class balancing, if not pass, all class id will be chosen by default
            excluded_cat_id_weight : dict[int, int] (optional)
                Eg: {-1: 2, 14: 1}
        '''


        cat_and_img_df = pd.merge(self.coco_df['images'], self.coco_df['annotations'], left_on='id',
                    right_on='image_id')[['category_id', 'image_id']]

        if cat_ids:
            if not excluded_cat_id_weight:
                raise ValueError('`excluded_cat_id_weight` must be set if the `cat_ids` is provided')
            is_cat = cat_and_img_df['category_id'].isin(cat_ids)
            cat_dist = cat_and_img_df[is_cat]['category_id'].value_counts().sort_index()
        else:
            cat_dist = cat_and_img_df['category_id'].value_counts().sort_index()


        cat_weight = balance_weight(cat_dist, sigma=2)
        if excluded_cat_id_weight:
            for k,v in excluded_cat_id_weight.items():
                if not (isinstance(v, int) or isinstance(v, float)):
                    raise TypeError('weight bust be number')
            cat_weight = {**cat_weight, **excluded_cat_id_weight}

        
        plt_bar_dist(cat_weight, 'cat weight')

        self.weighted_img_df['cat_weight'] = cat_and_img_df['category_id'].apply(
            lambda x: map_weight_dict(x, cat_weight))

        self.weighted_img_df['category_id'] = cat_and_img_df['category_id']

    # def set_noise_obj_weights(self):
    def set_sample_weight(self):
        def merge_weight(row):
            return row['angles_weight'] * row['cat_weight']

        self.weighted_img_df['sample_weight'] = self.weighted_img_df.apply(merge_weight,
                                                                axis=1)

        self.has_sample_weight = True


    def set_img_cat_angle_df(self):
        cat_and_img_df = cat_and_img_ids(self.weighted_img_df,
                                         self.coco_df['annotations'])
        cat_dist = values_count(cat_and_img_df, field='category_id')
        cat_weight = balance_weight(cat_dist, sigma=2)
        plt_bar_dist(cat_weight, 'cat weight')

        cat_and_img_df['cat_weight'] = cat_and_img_df['category_id'].apply(
            lambda x: map_weight_dict(x, cat_weight))
        self.img_cat_angle_df = cat_and_angle_weight(cat_and_img_df,
                                                     self.coco_df['images'])

    def get_batch_img_ids(self, n, by="image"):
        options = ["ann", "image"]

        if by == "ann":
            return self.anns_df["image_id"].sample(n)
        elif by == "image":
            if self.has_sample_weight:
                return self.weighted_img_df.sample(
                    n, weights='sample_weight')['id']
            else:
                return self.coco_df["images"]["id"].sample(n)
        else:
            raise ValueError(f"only {options} allowed")

    def plot_weight_sample_value_counts(self):
        plt_bar_dist(weighted_sample_value_counts(20000, 5,
                                                  self.weighted_img_df,
                                                  'angles', 'sample_weight'),
                     title='weigthed angles sample')

        plt_bar_dist(weighted_sample_value_counts(20000, 5,
                                                  self.weighted_img_df,
                                                  'category_id',
                                                  'sample_weight'),
                     title='weigthed categories sample')

    def plot_category_sample(self, bs:int = 4, loop_n:int = 1000, title=None):
        batch_img_ids = flat([self.get_batch_img_ids(bs, by='image') for i in range(loop_n)])
        test_anns = self.get_anns_by_img_ids(batch_img_ids)
        cat_ids = pd.DataFrame(test_anns)['category_id']
        plt_bar_dist(cat_ids.value_counts().sort_index(), title)


def create_paste_product(paste_data_yaml, paste_hyp_yaml, cache="front"):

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
        raise ValueError("front_img_path is not a valid file or directory path")

    if not coco_path.is_file() or coco_path.suffix != ".json":
        raise ValueError("coco_path is no a valid json file")

    paste_p = PasteWeightedProduct(
        paste_hyp_dict,
        coco_path,
        img_root_dir=front_img_path
    )
    if cache in ["front", "back"]:
        paste_p.cache_imgs(cache)

    return paste_p

