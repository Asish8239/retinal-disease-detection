import cv2
import numpy as np

def preprocess_retina(img):
    """
    Retinal preprocessing using CLAHE
    Improves vessel & lesion contrast
    """
    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)

    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img
