import numpy as np
from imgaug.augmentables.bbs import BoundingBox, BoundingBoxesOnImage
from imgaug.augmentables.segmaps import SegmentationMapsOnImage


def _is_array(x):
    if not isinstance(x, np.ndarray):
        raise TypeError("variable has to be numpy ndarray")


# --- image ---
def _is_color_img(img):
    _is_array(img)
    if not (img.ndim == 3 and img.shape[-1] == 3):
        raise ValueError("Color Image has to be in shape of (h, w, 3)")


def _is_grey_img(arr):
    _is_array(arr)
    if not arr.ndim == 2:
        raise ValueError("Array has to be in shape of (h, w)")


# --- mask ----
_is_mask = _is_grey_img


def _is_bool_mask(mask):
    _is_mask(mask)
    if mask.dtype != bool:
        raise TypeError("dtype in mask must be boolean")


def _is_segmap(segmap):
    if not isinstance(segmap, SegmentationMapsOnImage):
        raise TypeError("`segmap` is not an instance of `SegmentationMapsOnImage`")


# --- bbox ----
def _is_bbox(bbox):
    if len(bbox) != 4:
        raise ValueError("len of bbox should be 4")


def _is_bboxes(bboxes):
    bboxes = np.array(bboxes)
    if not (bboxes.ndim == 2 and bboxes.shape[-1] == 4):
        raise ValueError("bboxes should be an array of (n, 4)")


def _is_bbs(bbs):
    if not isinstance(bbs, BoundingBoxesOnImage):
        raise TypeError("`bbs` is not an instance of `BoundingBoxesOnImage`")


# -------- decorator ----------
# '''example implementations to decorate the type checkers'''
#
# // raw implementation
#    ------------------
# def is_color_img(arg_idx: int, key:str = None):
#     def accept_func(func):
#         def accept_args(*args, **kwargs):
#             img = args[arg_idx]
#             _is_color_img(img)
#             func(*args, **kwargs)
#         return accept_args
#     return accept_func
#
# // implement with decorator module
#    -------------------------------
# from decorator import decorator
#
# @decorator
# def is_color_img(func, idx=None, key=None, *args, **kw):
#     _is_color_img(args[idx])
#     func(*args, **kw)
#
#  // implement with dec_checker
#     --------------------------
# is_color_img_ = dec_checker(_is_color_img)
#


def dec_checker(checker_func):
    """example of using decorated type checker
    is_color_img = dec_checker(_is_color_img)

    @is_color_img(0)
    @is_bboxes(1)
    def get_bbs(img, bboxes)
        return BoundingBoxesOnImage(bboxes, shape=img.shape)
    """

    def accept_idx(arg_idx: int):
        def accept_func(func):
            def accept_args(*args, **kwargs):
                to_check = args[arg_idx]
                checker_func(to_check)
                func(*args, **kwargs)

            return accept_args

        return accept_func

    return accept_idx


is_color_img = dec_checker(_is_color_img)
is_grey_img = dec_checker(_is_grey_img)
is_mask = dec_checker(_is_mask)
is_segmap = dec_checker(_is_segmap)
is_bbox = dec_checker(_is_bbox)
is_bboxes = dec_checker(_is_bboxes)
is_bbs = dec_checker(_is_bbs)


# '''example of using decorated type checker'''
# @is_color_img(0)
# @is_bboxes(1)
# def get_bbs(img, bboxes)
#     return BoundingBoxesOnImage(bboxes, shape=img.shape)