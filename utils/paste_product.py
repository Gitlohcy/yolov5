from utils.gen_image import *
from utils.yolo_utils.file_util import read_color_imgs
from typing import List
import yaml
from pathlib import Path
from utils.yolo_utils.imgaug_util import stochastic_params, show_dist
from imgaug import parameters as iap
from utils.general import xywh2xyxy, xywhn2xyxy, xyxy2xywhn, xyn2xy
from torch import is_tensor
from utils.yolo_utils.type_checker import is_color_img
from utils.yolo_utils.bbox_util import convert_labels


def read_img(img_path):
    try:
        img = imageio.imread(img_path)
    except ValueError as e:
        print(f"file <{img_path}> cant be read")
        raise e
    
    return img

class PasteProduct:

    img_file_type = [".jpg", ".png", ".jpeg"]

    def __init__(
        self,
        hyp_dict,
        coco_path,
        img_root_dir=None,
    ):
        '''
        Parameters:
        -----------
        coco_path: str | Path
            path to coco format json file
        img_root_dir: str | Path (optional)
            path to root directory containing all the image files. If not provided, 
            it will set to the same directory with the coco json file
        '''

        
        self.set_coco(coco_path)
        self.set_coco_df()
        self.img_root_dir = img_root_dir if img_root_dir else self.coco_path.parent
        # self.set_mask(cls_names)
        self.set_front_fnames(self.img_root_dir)
        self.filter_front_img([]) # start filter for first time to remove file not found in self.front_fnames
        self.set_hyp_dict(hyp_dict)
        self.reset_augs()
        self.reset_data_dist()

        if self.img_root_dir.is_dir():
            self.set_front_fnames(self.img_root_dir)

    def set_back_fnames(self, back_img_path):
        self.back_img_path = Path(back_img_path)
        print("reading back_img paths...")
        self.back_fnames = pd.Series(
            fu.img_list_from(self.back_img_path, self.img_file_type)
        )

    def set_front_fnames(self, img_root_dir):
        self.front_fnames = [
            fname for fname in self.coco_df['images']['file_name']
            if (img_root_dir / fname).is_file()
        ]
        

    def set_coco(self, coco_path):
        self.coco_path = Path(coco_path)
        assert (
            self.coco_path.is_file() and self.coco_path.suffix == ".json"
        ), f"`{coco_path}` is not a valid json file"

        self.coco = COCO(coco_path)

    def set_coco_df(self):
        coco_json = boxx.loadjson(self.coco_path)
        boxx.tree(coco_json, deep=1)
        self.coco_df = {}
        self.coco_df["images"] = pd.DataFrame.from_records(self.coco.imgs).T
        self.coco_df["annotations"] = pd.DataFrame.from_records(self.coco.anns).T
        self.coco_df["categories"] = pd.DataFrame(self.coco.cats).T
        self.anns_df = self.coco_df["annotations"]

    def set_hyp_dict(self, hyp_dict):
        ## assign tuple for range between (min, max) in imgaug library
        keys_with_range = ["rotate", "batch_resize"]

        if "batch_resize_distribution" in hyp_dict and hyp_dict[
            "batch_resize_distribution"
        ] in ["normal", "uniform"]:

            hyp_dict["batch_resize"] = stochastic_params(
                *hyp_dict["batch_resize"], dist=hyp_dict["batch_resize_distribution"]
            )
            print(
                f"""resize in {hyp_dict["batch_resize_distribution"]} distribution,
                    range({hyp_dict['batch_resize']}) will be used as distribution's min max"""
            )
            print("plot resize distribution:")
            show_dist([hyp_dict["batch_resize"]])

            hyp_dict["rotate"] = tuple(hyp_dict["rotate"])
        else:
            for k in keys_with_range:
                hyp_dict[k] = tuple(hyp_dict[k])

        for c in "hsv":
            hyp_dict["hsv_" + c][1] = tuple(hyp_dict["hsv_" + c][1])

        self.hyp_dict = hyp_dict.copy()
        self.hyp_dict["m_blur_chance"] = hyp_dict["motion_blur"][0]
        self.hyp_dict["m_blur_kernel"] = tuple(hyp_dict["motion_blur"][1])
        self.hyp_dict["m_blur_angle"] = tuple(hyp_dict["motion_blur"][2])

        self.hyp_dict["dropout"] = {}
        self.hyp_dict["dropout"]["chance"] = hyp_dict["dropout"][0]
        self.hyp_dict["dropout"]["p"] = tuple(hyp_dict["dropout"][1])
        self.hyp_dict["dropout"]["per_channel"] = hyp_dict["dropout"][2]

    def reset_augs(self):
        self.adjust_hsv = iaa.WithColorspace(
            to_colorspace="HSV",
            from_colorspace="RGB",
            children=iaa.Sequential(
                [
                    iaa.Sometimes(
                        self.hyp_dict["hsv_h"][0],  # chance
                        color_chnl_adjust(0, self.hyp_dict["hsv_h"][1]),  # (min, max)
                    ),
                    iaa.Sometimes(
                        self.hyp_dict["hsv_s"][0],
                        color_chnl_adjust(1, self.hyp_dict["hsv_s"][1]),
                    ),
                    iaa.Sometimes(
                        self.hyp_dict["hsv_v"][0],
                        color_chnl_adjust(2, self.hyp_dict["hsv_v"][1]),
                    ),
                ]
            ),
        )

        self.aug_funcs_dict = {
            0: None,
            1: None,
            2: None,
            3: None,
            4: None,
            5: None,
            6: None,
            7: None,
            8: None,
            9: None,
            10: None,
            11: None,
            12: None,
            13: None,
            14: None,
        }

        self.motion_blur = iaa.MotionBlur(
            k=self.hyp_dict["m_blur_kernel"], angle=self.hyp_dict["m_blur_angle"]
        )

    def reset_data_dist(self):
        """Set the distribution for number of front img to paste in single back_img"""

        assert (
            len(self.hyp_dict["paste_dist"]) == self.hyp_dict["max_paste_n"]
        ), "length of paste_dist nid to be same with maximum paste num"

        self.n_products_dist = np.array(
            random.choices(
                range(1, self.hyp_dict["max_paste_n"] + 1),
                self.hyp_dict["paste_dist"],
                k=10000,
            )
        )  # ensure samples is big enough

    def get_anns_by_img_ids(self, img_ids: List[int]):
        '''img_id: only list of int accepted, cant be array'''
        img_ids = np.array(img_ids).astype('int')
        ann_ids = self.coco.getAnnIds(imgIds=list(img_ids))
        return self.coco.loadAnns(ann_ids)

    def get_mask_by_idx(self, idx):
        return self.anns_df.iloc[idx]["mask"]

    def get_mask_by_image_id(self, img_id):
        ann = self.coco.loadAnns(ids=[int(img_id)])[0]
        return self.coco.annToMask(ann)


    def get_img_fname(self, img_id):
        is_id = self.coco_df["images"]["id"] == img_id

        if is_id.any():
            return self.coco_df["images"][is_id]["file_name"].values[0]
        else:
            return None

    def get_catId_by_image_id(self, img_id):
        is_id = self.anns_df["image_id"] == img_id
        return self.anns_df[is_id]["category_id"].values[0]

    def get_batch_img_ids(self, n, by="ann"):
        options = ["ann", "image"]

        if by == "ann":
            return self.anns_df["image_id"].sample(n)
        elif by == "image":
            return self.coco_df["images"]["id"].sample(n)
        else:
            raise ValueError(f"only {options} allowed")

    def next_batch(self, n):
        '''the annotation receord should be find by `get_batch_img_ids` as all the filter logic
         will be done in the image_df
        '''
        # check len with img_ids batch
        def verify_batch_items(img_ids, batch_item):
            if len(img_ids) != len(batch_item):
                for img_id, batch_item in zip(img_ids, batch_item):
                    print(f"img_id:  {img_id}")
                    print(f"type batch_item: {type(batch_item)}")
                raise ValueError("Length of item in next batch does not match length of img_ids")
            

        file_names, imgs, masks, cls_ids = [], [], [], []

        # batch should be based on img_ids, as all the filter logic will done on image_df
        img_ids = self.get_batch_img_ids(n, by="image")
        anns = self.get_anns_by_img_ids(img_ids)

        

        for ann in anns:
            img_id = ann['image_id']
            img_record = self.coco.imgs.get(img_id, None)
            if img_record:
                fname = img_record['file_name']
                fpath = self.img_root_dir/fname
                if not fpath.is_file():
                    print(f"file <{fname}> not found skip requested image")
                    continue
                
                mask = self.coco.annToMask(ann)
                if mask is None:
                    print(f"segmentation not found for ann_id: <{ann['id']}>")
                    continue
                
                masks.append(mask)
                file_names.append(fname)
                imgs.append(read_img(fpath))
                cls_ids.append(ann['category_id'])
            else:
                print(f'image_id: <{img_id}>not found')
                continue


        for batch_item in [file_names, imgs, masks, cls_ids]:
            verify_batch_items(img_ids, batch_item)

        return file_names, imgs, masks, cls_ids

    def show_next_batch(self, n, show_mask=True):
        def draw_mask(img, mask):
            return iu.draw_mask(img, iu.get_segmap(img, mask))

        fnames, imgs, masks, cls_ids = self.next_batch(n)
        imgs_to_show = (
            [draw_mask(img, mask) for img, mask, in zip(imgs, masks)]
            if show_mask
            else imgs
        )

        pu.show_batch(imgs_to_show, titles=fnames)

    def filter_front_img(self, corrupted_imgs):
        """filter img on coco_df
        Args:
        ----
        corrupted_imgs: List[str], optional
            filtered the corrupted img that match the `file_name` field in coco_df
        Eg:
        [ 'h45__wangwang_coco_orange/0000028.jpg',
        'h45__wangwang_coco_orange/0000029.jpg']
        """

        if len(corrupted_imgs):
            is_corrupted = self.coco_df["images"]["file_name"].isin(corrupted_imgs)
            self.coco_df["images"] = self.coco_df["images"][~is_corrupted]

        fname_is_exist = self.coco_df["images"]["file_name"].isin(self.front_fnames)
        id_is_match = self.coco_df["images"]["id"].isin(self.anns_df["image_id"])
        img_is_chosen = fname_is_exist & id_is_match
        self.coco_df["images"] = self.coco_df["images"][img_is_chosen]
        self.coco_df["images"].reset_index(inplace=True, drop=True)

    def cache_imgs(self, which):
        if which == "back":
            self.back_imgs = {p.name: read_img(p) for p in tqdm(self.back_fnames)}

        elif which == "front":
            # coco
            # self.back_imgs = {p.name: read_img(p) for p in tqdm(self.back_fnames)}
            tqdm.pandas()
            fname_is_exist = self.coco_df["images"]["file_name"].isin(self.front_fnames)
            img_is_chosen = self.coco_df["images"][fname_is_exist]["id"].isin(
                self.anns_df["image_id"]
            )

            img_df = self.coco_df["images"]
            self.front_imgs = pd.Series(
                img_df["file_name"][img_is_chosen].progress_apply(
                    lambda fname: read_img(self.front_img_path / fname)
                ),
                index=img_df["id"][img_is_chosen],
            ).to_dict()

        else:
            raise ValueError("only `back` or `front` is allowed")

    def paste_front_imgs(self, back_img, num2gen=1):
        pasted_back_img_list = []
        clean_bbs_list = []

        ## start generate
        n_products_per_img = random.choices(self.n_products_dist, k=num2gen)[0]

        fnames, imgs, masks, cls_ids = self.next_batch(n_products_per_img)
        img_segmap_cls = list(zip(*[imgs, masks, cls_ids]))

        # augmentation on small_imgs
        resize_seqs = [
            [
                batch_resize(self.hyp_dict["batch_resize"]),
                depth_resize,
            ]
            for depth_resize in depth_level_resize(
                len(img_segmap_cls), min_size=self.hyp_dict["depth_min_size"]
            )
        ]

        augmented_small_imgs = []
        for resize_seq, (img, segmap, cls_id) in zip(resize_seqs, img_segmap_cls):
            aug_seqs = [
                *resize_seq,
                iaa.Rotate(self.hyp_dict["rotate"]),
                self.adjust_hsv,
            ]
            aug_seqs = append_selective_aug(
                aug_seqs, cls_id, self.aug_funcs_dict, self.hyp_dict["class_aug"]
            )
            aug_seqs = iaa.Sequential(aug_seqs)
            augmented_img, augmented_segmap = aug_front_img(img, segmap, aug_seqs)
            augmented_small_imgs.append([augmented_img, augmented_segmap, cls_id])

        ## back_img padding
        # back_img = read_background_img(back_img_list)
        ws, hs = imgs_wh([img for img, _, _ in augmented_small_imgs])
        padded_back_img = pad_back_img_to_fixedSize(back_img, (ws.max(), hs.max()))

        ## generate coords
        rand_coords = get_rand_cell_coords(back_img, 10)
        ph, pw, _ = np.array(padded_back_img.shape) - np.array(back_img.shape)
        padded_rand_coords = rand_coords.copy()
        padded_rand_coords += [pw / 2, ph / 2]  # size of padding for each side

        ## pasting
        bboxes = []
        for i, (img, segmap, cls_id) in enumerate(augmented_small_imgs):
            bool_mask = segmap.get_arr() > 0
            padded_back_img, bbox = paste_into_img2(
                img, padded_back_img, padded_rand_coords[i], bool_mask
            )
            aug_during_paste(
                padded_back_img,
                bbox,
                bool_mask,
                self.motion_blur,
                active_chance=self.hyp_dict["m_blur_chance"],
            )
            bboxes.append([*bbox, cls_id])

        ## crop
        bbs = iu.get_bbs(padded_back_img, bboxes)
        bih, biw, _ = back_img.shape
        pasted_back_img, pasted_bbs = iaa.CenterCropToFixedSize(height=bih, width=biw)(
            image=padded_back_img, bounding_boxes=bbs
        )
        pasted_bbs = pasted_bbs.clip_out_of_image()

        ## remove overlap bbox
        bbox_to_remove = remove_overlaped_bbox(
            self.hyp_dict["overlap_thereshold"],
            augmented_small_imgs,
            padded_rand_coords,
            padded_back_img,
        )
        test_pasted_bbs = np.array(pasted_bbs.bounding_boxes)
        clean_bbs = BoundingBoxesOnImage(
            test_pasted_bbs[~bbox_to_remove], pasted_back_img
        )

        bboxes = bbs_to_yoloList(clean_bbs)

        pasted_back_img = self.aug_after_pasted(pasted_back_img)

        return pasted_back_img, bboxes

    def aug_after_pasted(self, img):
        # self.hyp_dict["dropout"] = {}
        # self.hyp_dict["dropout"]["chance"] = 0.2
        # self.hyp_dict["dropout"]["per_channel"] = 0.9
        # self.hyp_dict["dropout"]["p"] = (0, 0.2)
        return iaa.Sequential(
            [
                iaa.Sometimes(
                    self.hyp_dict["dropout"]["chance"],
                    iaa.Dropout(
                        p=self.hyp_dict["dropout"]["p"],
                        per_channel=self.hyp_dict["dropout"]["per_channel"],
                    ),
                )
            ]
        )(image=img)

    def gen_back_img(self, n):
        back_fnames = pd.Series(self.back_fnames)
        return (
            self.paste_front_imgs(back_img)
            for back_img in tqdm(read_color_imgs(back_fnames, n), total=n)
        )

    def gen_then_save(self, n, img_dest: Path, lbl_dest: Path):
        mkdir_if_notExist(Path(img_dest))
        mkdir_if_notExist(Path(lbl_dest))

        for img, bbox in self.gen_back_img(n):
            fu.write_img_and_bboxes(img, bbox, img_dest, lbl_dest)



class PasteOnLabeledImage(PasteProduct):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _paste_on_labeled_img(self, back_img, labels):
        '''paste the segmented front_img into back_img with existing labeled bounding boxes
        labels should be in [class_id, x1, y1, x2, y2] format

        back_img: np.ndarray
            background img to be pasted with front_img. 
             only color img (H x W x 3)is allowed, this issue is supposed to be fixed in future.

        labels: np.ndarray | torch.tensor
            labels should be in [class_id, x1, y1, x2, y2] format with the shape of N x 5
        '''

        back_img, labels = self.paste_front_imgs(back_img, num2gen=1)
        return back_img, labels

    def paste_on_labeled_img(self, back_img, labels, label_format='xyxy'):
        '''paste the segmented front_img into back_img with existing labeled bounding boxes
        labels should be in [class_id, x1, y1, x2, y2] format

        back_img: np.ndarray
            background img to be pasted with front_img. 
             only color img (H x W x 3)is allowed, this issue is supposed to be fixed in future.

        labels: np.ndarray | torch.tensor
            labels should be formated in [class_id, *bbox] with the shape of N x 5
            the bbox format can be specify in the bbox_format, which eventually will transform into 
            N x [cls_id, x1, y1, x2, y2]

        bboxx_format: str {'xyxy', 'xywh', 'xywh_normed'}
            Determines the type of the bbox and will be transform into 2 dimension array with
            the format [[cls_id, x1, y1, x2, y2]]
        
            format allowed:

                'xyxy' (default) : array like [[class_id, x1, y1, x2, y2]] with dtype (int)

                'xywh' : array like [[class_id, x, y  width, height]] with dtype (int)

                'xywh_normed' : array like [[class_id, x, y, width, height]] (normalized) with dtype (float32)
        '''
        if not is_color_img(back_img):
            raise ValueError('only RGB color img with np.ndarray format is allowed')

        labels = convert_labels(labels, label_format, 'xyxy')

        if is_tensor(labels):
            label_type = 'tensor'
            labels = labels.numpy().astype('int')
        elif isinstance(labels, np.ndarray):
            label_type = 'numpy'
        else:
            raise TypeError('Labels type not supported')

        back_img, labels = self._paste_on_labeled_img(back_img, labels)
        labels = convert_labels(labels, 'xyxy', label_format)


        if label_format == 'tensor':
            labels = torch.from_numpy(labels)
        
        return back_img, labels


def create_paste_instance(paste_data_yaml, paste_hyp_yaml, cache="front"):

    with open(str(paste_data_yaml)) as f:
        paste_data_dict = yaml.load(f, Loader=yaml.SafeLoader)
    with open(str(paste_hyp_yaml)) as f:
        paste_hyp_dict = yaml.load(f, Loader=yaml.SafeLoader)

    # input
    back_img_path = (
        Path(paste_data_dict["back_img"]) if "back_img" in paste_data_dict else None
    )

    front_img_path = Path(paste_data_dict["front_img"])
    coco_path = Path(paste_data_dict["coco_path"])

    if not (front_img_path.is_file() or front_img_path.is_dir()):
        raise ValueError("front_img_path is no a valid file or directory path")

    if not coco_path.is_file() or coco_path.suffix != ".json":
        raise ValueError("coco_path is no a valid json file")

    paste_p = PasteProduct(
        paste_hyp_dict,
        coco_path,
        front_img_path=front_img_path,
        back_img_path=back_img_path,
    )
    if cache in ["front", "back"]:
        paste_p.cache_imgs(cache)

    return paste_p