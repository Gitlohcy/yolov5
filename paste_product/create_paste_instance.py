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


# In[2]:

from pathlib import Path
import sys

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
print(f"ROOT:  {ROOT}")
# ROOT = ROOT.relative_to(Path.cwd())  # relative



from typing import List
from utils.yolo_utils.general import *
import utils.yolo_utils.file_util as fu
import utils.yolo_utils.plot_util as pu
import matplotlib.pyplot as plt
import re
from utils.paste_product import PasteProduct
from utils.paste_product import create_paste_instance

# In[3]:


np.random.seed(12346)

# kaggle = Path('/kaggle')
# in_path = kaggle/'input'
# out_path = kaggle/'working'

project_dir = Path.home()/'yolov5'


fi_path = Path('/mnt/disks/lightbox_china_train') #front images
train_bi_path = project_dir/'datasets'/'coco128'/'images'/'train2017'
len(train_bi_path.ls()), fi_path.ls()
# val_bi_path = in_path/'coco2017/val2017/val2017'


# In[4]:


'''create img txt'''
fu.f_writelines(train_bi_path.ls(), './train_bi_img.txt')


# In[5]:





# In[6]:


def weighted_sample_values_count(num, df, field, weights_col, frac=0.5):
    def sample_counts(df, n, fraction=False):
        if fraction:
            return df.sample(frac=n, weights=weights_col)[field].value_counts().sort_index()
        else:
            return df.sample(n, weights=weights_col)[field].value_counts().sort_index()

    #if n_sample >= num: ??
    samples_dist = sample_counts(df, frac, fraction=True)
    n_sample = samples_dist.values.sum()
    if n_sample >= num:
        print('warning: num of sample required is lower than fraction, sampled class might be imbalanced')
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


# In[7]:


def values_count(df, field=None):
    if field:
        return df[field].value_counts().sort_index()

    return df.value_counts().sort_index()

def map_weight_dict(field, weight_dict):
    return weight_dict.get(field, 0)


# In[8]:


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
    for i in range(batches-1):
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


# # train



# In[11]:




# In[12]:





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

    img_df['angles_weight'] = img_df['angles'].apply(lambda x: map_weight_dict(x, angle_weights))
    return img_df[['file_name', 'id', 'angles', 'angles_weight']]




# In[14]:




def cat_and_img_ids(img_df, ann_df):
    return pd.merge(img_df, ann_df,
         left_on='id', right_on='image_id')[['category_id', 'image_id']]


def balance_weight(values_count: pd.Series, sigma=1):
    '''balance the img to be chosen by inversing the distribution of categories occurance'''
    def mean_normalize(a):
        return (a-a.mean())/a.std()
    
    def min_max_normalize(a):
        return (a-a.min())/(a.max()-a.min())
    
    def normalize(a):        
        try:
            normed_a = min_max_normalize(a)
            
        except ZeroDivisionError:
            normed_a = mean_normalize(a)
            normed_a = normed_a + abs(normed_a.min())
            
        return normed_a
        
    inverse_deviation = -(values_count.values - values_count.values.mean()) 
#     max_deviation = cat_dist.values - cat_dist.values.max()
    return dict(zip(cat_dist.index, 
                    normalize(inverse_deviation) + sigma))





# # cat_weight and angle_weight

# In[15]:


def cat_and_angle_weight(cat_and_img_df, img_df_with_angle_weight):
    def merge_weight(row):
        return row['angles_weight'] * row['cat_weight']
    
    img_cat_angle_df = pd.merge(cat_and_img_df, img_df_with_angle_weight, 
                    left_on='image_id', right_on='id')[['image_id', 'category_id', 'angles', 'angles_weight', 'cat_weight']]
    img_cat_angle_df['sample_weight'] = img_cat_angle_df.apply(merge_weight, axis=1)
    return img_cat_angle_df


corrupted_imgs = ['h45__wangwang_coco_orange/0000028.jpg',
                  'h45__wangwang_coco_orange/0000029.jpg',
                  'h45__wangwang_coco_orange/0000030.jpg']

paste_data_yaml = ROOT/'paste_product'/'train_data.yaml'
paste_hyp_yaml = ROOT/'paste_product'/'train_hyp.yaml'

pp_train = create_paste_instance(paste_data_yaml, paste_hyp_yaml, cache=None)
pp_train.filter_front_img(corrupted_imgs)
set_angle_weights(pp_train.coco_df['images'])

cat_and_img_df = cat_and_img_ids(pp_train.coco_df['images'], pp_train.coco_df['annotations'])
cat_dist = values_count(cat_and_img_df, field='category_id')
cat_weight = balance_weight(cat_dist, sigma=2)
plt_bar_dist(cat_weight, 'cat weight')

cat_and_img_df['cat_weight'] = cat_and_img_df['category_id'].apply(lambda x: map_weight_dict(x, cat_weight))

weigthed_cat_values_count = weighted_sample_value_counts(20000, 5, cat_and_img_df, 'category_id', 'cat_weight')
plt_bar_dist(weigthed_cat_values_count, 'sampled_cat_occurances')


cat_and_img_df['cat_weight'] = cat_and_img_df['category_id'].apply(lambda x: map_weight_dict(x, cat_weight))
img_cat_angle_df = cat_and_angle_weight(cat_and_img_df, pp_train.coco_df['images'])

plt_bar_dist(
    weighted_sample_value_counts(20000, 5, img_cat_angle_df, 'angles', 'sample_weight'),
    title='weigthed angles sample'
)

plt_bar_dist(
    weighted_sample_value_counts(20000, 5, img_cat_angle_df, 'category_id', 'sample_weight'),
    title='weigthed categories sample'
)
# plot_weighted_sample(img_cat_angle_df, 'angles', 'sample_weight')
# plot_weighted_sample(img_cat_angle_df, 'category_id', 'sample_weight')


# In[16]:


def get_batch_img_ids(self, n, by="ann"):
    options = ["ann", "image"]

    if by == "ann":
        return self.anns_df["image_id"].sample(n)
    elif by == "image":
        return self.img_cat_angle_df.sample(n, weights='sample_weight')['image_id']
#         return self.coco_df["images"].sample(n, weights='angles_sample_weight')['id']
    else:
        raise ValueError(f"only {options} allowed")
        
PasteProduct.img_cat_angle_df = img_cat_angle_df
pp_train.get_batch_img_ids = get_batch_img_ids


# In[16]:


# '''Not enough RAM to cache all, only cache part of imgs'''
# tqdm.pandas()

# total_valid_imgs = len(pp_train.coco_df['images'])
# img_df = pp_train.coco_df['images'][:(total_valid_imgs//2)]

# pp_train.front_imgs = pd.Series(img_df['file_name'].progress_apply(
#                                     lambda fname: imageio.imread(pp_train.front_img_path/fname)),
#                                 index=img_df['id']).to_dict()


# # val

# In[17]:


# %%writefile val_data.yaml
# back_img: ./val_bi_img.txt
# front_img: /kaggle/input/lightbox-china-1/images
# coco_path: /kaggle/input/lightbox-china-1/clean_coco.json


# In[18]:


# %%writefile val_hyp.yaml
# #     chance, (min, max)
# hsv_h: [0.7, [-2, 2]]   
# hsv_s: [0.7, [-20, 60]]
# hsv_v: [0.9, [-30, 60]]

# rotate: [-360, 360]   # (min, max)
# overlap_thereshold: 0.75  # thereshold to remove overlap bbox
# depth_min_size: 0.3   # minimum size depth level resize
# batch_resize: [0.3, 0.7]  # (min, max)
# batch_resize_distribution: 'uniform'
# class_aug: 0.01  # chance for class level optional augmentation
# motion_blur: [0.4, [5,20], [0, 360]]  #chance, kernel_size, angle
# dropout: [0.1, [0, 0.2], 0.9]   # chance, dropout_rate, per_channel

# max_paste_n: 10   # maximum num of small images to paste in background
# paste_dist: [4, 4.5, 3.5, 3, 1, 1, 1, 1, 1, 1]  # weighted paste_n distribution


# In[19]:


# corrupted_imgs = ['h45__wangwang_coco_orange/0000028.jpg',
#                   'h45__wangwang_coco_orange/0000029.jpg',
#                   'h45__wangwang_coco_orange/0000030.jpg']

# pp_val = create_paste_instance('val_data.yaml', 'val_hyp.yaml', cache=None)
# pp_val.filter_front_img(corrupted_imgs)

# #share same front images (cached)
# # pp_val.front_fnames = pp_train.front_fnames
# # pp_val.front_imgs = pp_train.front_imgs


# # gen and save images

# In[17]:





# In[31]:


n=5
boxx.show([img for img, bbox in pp_train.gen_back_img(n)])


# In[18]:


gen_path = project_dir/'datasets'/'gen'

# train
train_path = gen_path/'train'
pp_train.gen_then_save(5, train_path/'images', train_path/'labels')

# val
# val_path = gen_path/'val'
# pp_val.gen_then_save(4000, val_path/'images', val_path/'labels')


# In[19]:


train_img_paths = pd.Series((train_path/'images').ls())
n = 5

print('train_imgs:')

pu.show_batch(
    [imageio.imread(p) for p in train_img_paths.sample(n)]
)


# In[22]:


# val_img_paths = pd.Series((val_path/'images').ls())
# n = 6

# print('val_imgs:')
# pu.show_batch(
#     [imageio.imread(p) for p in val_img_paths.sample(n)]
# )



