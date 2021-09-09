import argparse

import yaml

from wandb_utils import WandbLogger

WANDB_ARTIFACT_PREFIX = 'wandb-artifact://'


def create_dataset_artifact(opt):
    with open(opt.data) as f:
        data = yaml.load(f, Loader=yaml.SafeLoader)  # data dict
    debug_info(opt, data)
    print('stop')
    logger = WandbLogger(opt, '', None, data, job_type='Dataset Creation')


from pprint import pprint


def debug_args():
    chess_path = '/home/cheeyung/yolov5/wandb_flow/chess/chess_data.yaml'
    parser = argparse.Namespace(data=chess_path,
                                single_cls=False,
                                project='YOLOv5')
    return parser

def dash(n=25):
    print('_'*n)

def debug_info(opt, data):
    print('debug_info:')
    dash()
    print('opt:')
    pprint(vars(opt))
    dash()
    print('data')
    pprint(data)
    dash()
    


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',
                        type=str,
                        default='data/coco128.yaml',
                        help='data.yaml path')
    parser.add_argument('--single-cls',
                        action='store_true',
                        help='train as single-class dataset')
    parser.add_argument('--project',
                        type=str,
                        default='YOLOv5',
                        help='name of W&B Project')

    # opt = parser.parse_args()
    opt = debug_args()
    opt.resume = False  # Explicitly disallow resume check for dataset upload job
    
    create_dataset_artifact(opt)
