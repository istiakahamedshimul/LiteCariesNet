"""Prepare photographs for the models."""

import cv2
import numpy as np
from PIL import Image

from .settings import BORDER_GRAY, CELL_SIZE, IMAGE_HEIGHT, IMAGE_WIDTH


def fit_photo(path):
    """Fit the whole photograph into 640 x 480 without changing its proportions; fill the border with gray.

    Returns the picture, the resized photograph alone, and (width, height, left, top) of the photograph in the picture.
    """
    pixels = np.asarray(Image.open(path).convert("RGB"))
    height, width = pixels.shape[:2]
    scale = min(IMAGE_WIDTH / width, IMAGE_HEIGHT / height)
    new_width, new_height = int(round(width * scale)), int(round(height * scale))
    resized = cv2.resize(pixels, (new_width, new_height),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    left, top = (IMAGE_WIDTH - new_width) // 2, (IMAGE_HEIGHT - new_height) // 2
    picture = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), BORDER_GRAY, "uint8")
    picture[top:top + new_height, left:left + new_width] = resized
    return picture, resized, (scale * width, scale * height, left, top)


def tooth_target(resized, left, top):
    """Rough map of the teeth, made from color alone and used only as a training target.

    Teeth are less red than gums, bright, and slightly yellow; metal and gloves are neutral or blue.
    """
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB).astype(int)
    lightness, red_green, blue_yellow = lab[..., 0], lab[..., 1], lab[..., 2]
    limit, _ = cv2.threshold(red_green.astype("uint8"), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((red_green < limit) & (lightness > 105) & (blue_yellow > 131)).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), "uint8"))
    whole = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), "float32")
    whole[top:top + mask.shape[0], left:left + mask.shape[1]] = mask
    return cv2.resize(whole, (IMAGE_WIDTH // CELL_SIZE, IMAGE_HEIGHT // CELL_SIZE), interpolation=cv2.INTER_AREA)


def prepare_photo(path):
    """Picture (480 x 640 x 3), tooth map (30 x 40), and place of the photograph in the picture."""
    picture, resized, place = fit_photo(path)
    return picture, tooth_target(resized, place[2], place[3]), place
