import cv2
import numpy as np
import reduce_glare as red_glare
from reduce_glare import apply_poly_functions




def preprocesare(img):

    img_sharp = bilateral_filtering_and_mask(img, k=2.8)
    l_retinex = red_glare.apply_retinex_on_ch_l(img_sharp)
    l_ret_poly = apply_poly_functions(l_retinex)
    img_masked, mask_f = red_glare.reconstruct_glare(cv2.cvtColor(l_ret_poly, cv2.COLOR_LAB2BGR))
    final = apply_glare_correction(img, img_masked, mask_f)
    img_masked, mask_f,negru = red_glare.reconstruct_shadow(final)
    final = apply_glare_correction(img, img_masked, mask_f)
    return final,negru

def apply_glare_correction(original_img, img_masked, mask):
    mask_bool = mask > 0
    img_corrected = original_img.copy()
    img_corrected[mask_bool] = img_masked[mask_bool]
    return img_corrected



def bilateral_filtering_and_mask(img, k=2,sigmaColor=150,sigmaSpace=150):
    filtered = cv2.bilateralFilter(img, d=15, sigmaColor=sigmaColor, sigmaSpace=sigmaSpace)
    mask = cv2.subtract(img, filtered)
    sharpened = cv2.add(img, (k * mask).astype(np.uint8))
    return sharpened

