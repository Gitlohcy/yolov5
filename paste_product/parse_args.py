#!/usr/bin/env python
# coding: utf-8

# In[1]:


from pathlib import Path
import argparse
from pprint import pprint


# In[2]:


def dash(n=100):
	print('-'*n)


# In[3]:


yolo_dir = Path.home()/'yolov5'

yaml_dir = yolo_dir/'data'/'test_training'
train_txt = yaml_dir/'train_sampled_images.txt'
val_txt = yaml_dir/'val_sampled_images.txt'


# In[4]:


str(train_txt)


# In[5]:


'''args with file_paths'''

yaml_dir = yolo_dir/'data'/'test_training'
hyp_custom_yaml = (yaml_dir/'hyp_custom.yaml').resolve()
data_yaml = (yaml_dir/'lightbox_test_data.yaml').resolve()

file_path_args = {
    'hyp' : hyp_custom_yaml,
    'data' : data_yaml,
    'weights' : yolo_dir/'yolov5s.pt',
    'cfg' : yolo_dir/ 'models/yolov5s.yaml'
}


# In[6]:


def get_default_args():
    return {
        'artifact_alias': 'latest',
        'adam': False,
        'bbox_interval': -1,
        'bucket': '',
        'cache': None,
        'device': '',
        'entity': None,
        'evolve': None,
        'exist_ok': False,
        'freeze': 0,
        'image_weights': False,
        'label_smoothing': 0.0,
        'linear_lr': False,
        'local_rank': -1,
        'multi_scale': False,
        'noautoanchor': False,
        'noval': False,
        'patience': 100,
        'quad': False,
        'rect': False,
        'single_cls': False,
        'sync_bn': False,
        'workers': 8
    }

def merge_args(train_args, file_path_args):
    return {**train_args,**file_path_args, **get_default_args()}

def parse_args(train_args, file_path_args):
    merged_dict = merge_args(train_args, file_path_args)
    return argparse.Namespace(**merged_dict)


train_options = {
        'project' : 'debug',
        'name' : 'test_opt',

        'epochs' : 1,
        'batch_size' : 32,
        'imgsz' : 640,
        'nosave' : False,
        'upload_dataset': False,
}

train_namespace = parse_args(train_options, file_path_args)
print(train_namespace)
dash()


# In[7]:


def print_if_keys_in_dict(dict_with_keys, dict_to_checked):
    pprint({k:v for k,v in dict_to_checked.items() if k in dict_with_keys.keys()})
    dash()


merged_train_args = merge_args(train_options, file_path_args)

print_if_keys_in_dict(train_options, merged_train_args)
print_if_keys_in_dict(file_path_args, merged_train_args)
print_if_keys_in_dict(get_default_args(), merged_train_args)

