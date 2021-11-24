from typing import Tuple
from utils.tools.type_checker import is_color_img, is_bool_mask
from utils.tools.image import mask_area
import numpy as np

class PasteMaskedImage:
    def __init__(self, back_img, save_mask=False):
        if not is_color_img(back_img):
            raise ValueError('expect RGB color img')
        self.back_img = back_img
        self._save_mask = save_mask
        self.paste_sequence = 0
        self.back_mask = None
        if self._save_mask:
            self.back_mask = np.zeros_like(back_img[:,:,0])
             # 0 is background in mask, max sequence is 255 as uint8 array
            self.visible_mask_areas = []

    def _verify_save_mask(self):
        if not self._save_mask:
            raise ValueError('save_mask is False, cant perform related operations')

    def _paste_visible_mask_on_back_mask(self, visible_mask, bbox):

        self._verify_save_mask()
        x1, y1, x2, y2 = bbox
        
        self.paste_sequence += 1
        if self.back_mask[y1:y2, x1:x2].shape == visible_mask.shape:
            self.back_mask[y1:y2, x1:x2][visible_mask.astype('bool')] = self.paste_sequence
        else:
            print('shape not equal in paste_visible_mask_on_back_mask')

    def find_visible_mask_on_back_img(self):
        '''used to find the visible_mask after sequence of pasting, only support 255 instance to be pasted for uint8 image '''
        self._verify_save_mask()
        return [(self.back_mask == idx) for idx in range(1, self.paste_sequence+1)] #start at 1, as 0 is mask background


    def cal_visible_mask_areas(self):
        self.visible_mask_areas = [mask_area(m) for m in self.find_visible_mask_on_back_img()]

    
    def paste_object(self, front_img, front_mask, coord: Tuple, bbox_from_visible=False):

        if not (len(front_mask) and is_bool_mask(front_mask)):
            raise ValueError('front mask must be boolean mask')

        x_coord, y_coord = coord

        src_h, src_w, _ = front_img.shape
        dst_h, dst_w, _ = self.back_img.shape

        x_offset, y_offset = x_coord-int(src_w/2), y_coord-int(src_h/2)
        y1, y2 = max(y_offset, 0), min(y_offset + src_h, dst_h)
        x1, x2 = max(x_offset, 0), min(x_offset + src_w, dst_w)
        y1_m = 0 if y1>0 else -y_offset
        x1_m = 0 if x1>0 else -x_offset
        y2_m = src_h if y2<dst_h-1 else dst_h - y_offset 
        x2_m = src_w if x2<dst_w-1 else dst_w - x_offset

        bbox = []
            
        if y1_m>=src_h or x1_m>=src_w or y2_m<0 or x2_m<0:
            return self.back_img, bbox, None, None


        visible_back = self.back_img[y1:y2, x1:x2]
        visible_front = front_img[y1_m:y2_m, x1_m:x2_m]
        
        visible_mask = front_mask[y1_m:y2_m, x1_m:x2_m]
        visible_back[visible_mask] = visible_front[visible_mask]
        bbox = [x1,y1,x2,y2]


        if self._save_mask:
            self._paste_visible_mask_on_back_mask(visible_mask, bbox)
        

        return self.back_img, bbox, visible_front, visible_mask




