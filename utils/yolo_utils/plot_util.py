import matplotlib.pyplot as plt
import numpy as np
import cv2
from .type_checker import is_array
from typing import List, Callable


def show_grid(
    imgs: List[np.ndarray],
    map_title: Callable = None,
    titles: List = None,
    cmap="viridis",
    axis=None,
    ncols=3,
    figsize=(10, 10),
    **fig_kw
):
    """show grid with required of columns, the number of rows is calculated

    Example:
        show_grid(
            merged_imgs,
            map_title=lambda img: img.shape,
            ncols=6,
            figsize=(20, 10),
            axis='off'
        )
    """

    ncols = min(len(imgs), ncols)
    rmd = len(imgs) % ncols
    extra_row = 1 if rmd else 0
    nrows = len(imgs) // ncols + extra_row

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, **fig_kw)
    axes = axes.ravel() if is_array(axes) else [axes]

    # hide empty ax in last row
    if rmd:
        for i in range(ncols - rmd):
            axes[-(i + 1)].axis("off")

    if not titles:
        titles = tuple(map(map_title, imgs)) if map_title else None

    for i, img in enumerate(imgs):
        axes[i].imshow(img, cmap=cmap)
        if axis:
            axes[i].axis(axis)
        if titles:
            axes[i].set_title(titles[i])


def show_beside(
    imgs,
    map_title: Callable = None,
    titles: List = None,
    cmap="viridis",
    axis=None,
    **fig_kw
):
    show_grid(imgs, map_title, titles, cmap=cmap, axis=axis, ncols=len(imgs), **fig_kw)


def show_below(
    imgs,
    map_title: Callable = None,
    titles: List = None,
    cmap="viridis",
    axis=None,
    **fig_kw
):
    show_grid(imgs, map_title, titles, cmap=cmap, axis=axis, ncols=1, **fig_kw)


show_batch = show_grid


# draw
def draw_circle(
    image, center_coordinates, radius=5, color=(0, 0, 255), thickness=3, copy=False
):
    to_draw = image.copy() if copy else image

    center_coordinates = tuple(map(int, center_coordinates))
    cv2.circle(to_draw, center_coordinates, radius, color, thickness)

    if copy:
        return to_draw


def draw_line(image, xyxy, color=(0, 0, 0), thickness=2, copy=False):
    to_draw = image.copy() if copy else image

    x1, y1, x2, y2 = list(map(int, xyxy))
    cv2.line(to_draw, (x1, y1), (x2, y2), color, thickness=thickness)

    if copy:
        return to_draw
