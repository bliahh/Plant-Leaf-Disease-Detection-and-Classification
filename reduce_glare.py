import math
import cv2
import numpy as np
import generic as gen
from skimage.restoration import inpaint



def single_scale_retinex(img, sigma):

    retinex = np.log10(img) - np.log10(cv2.GaussianBlur(img, (0, 0), sigma))
    return retinex

def multi_scale_retinex(img, sigma_list):
    img = np.float32(img) + 1.0
    retinex = np.zeros_like(img)

    for sigma in sigma_list:
        retinex += single_scale_retinex(img, sigma)

    retinex = retinex / len(sigma_list)

    return retinex

def apply_retinex_on_ch_l(img):
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(img_lab)
    l_retinex = gen.normalize_for_display(multi_scale_retinex(l, [10, 20, 30, 40, 140, 150,160,170, 180, 200,300]))
    final = cv2.merge([l_retinex, a, b]);
    return final



def first_polynomial_function(image):
    """
    Implementation of first polynomial function.

    Input:
    --------
        image: Opencv's BGR Image
    table = np.array([1.657766 * i - 0.009157128 * (i ** 2) + 0.00002579473 * (i ** 3)

    More detail at `Documentation.pdf`
    """
    table = np.array([1.657766 * i - 0.009157128 * (i ** 2) + 0.00002579473 * (i ** 3)
                         for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def second_polynomial_function(image):
    """
    Implementation of second polynomial function.

    Input:
    --------
        image: Opencv's BGR Image
        -4.263256 * math.exp(-14) + 1.546429 * i - 0.005558036 * (i ** 2) + 0.00001339286 * (i ** 3)

    More detail at `Documentation.pdf`
    """

    table = np.array([
        +4.263256 * math.exp(1) + 1.546429 * i - 0.005558036 * (i ** 2) + 0.00001339286 * (i ** 3)
        for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)


def apply_poly_functions(img):
    #img2=cv2.cvtColor(img, cv2.COLOR_LAB2BGR);
    l,a,b=cv2.split(img);
    l=second_polynomial_function(first_polynomial_function(l));
    img2=cv2.merge([l,a,b]);
    return img2




def reconstruct_glare(img):


    #input: BGR


    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    mask_leaf=cv2.inRange(a,0,110)



    _, mask_l = cv2.threshold(l, 210, 255, cv2.THRESH_BINARY)
    _, mask_ww = cv2.threshold(l, 210, 255, cv2.THRESH_BINARY)
    # _, mask_b= cv2.threshold(l, 0, 45, cv2.THRESH_BINARY)
    # mask_l=cv2.bitwise_or(mask_l,mask_b)
    prag_a, prag_b = 15, 20
    mask_a = cv2.inRange(a, 128 - prag_a, 128 + prag_a)
    mask_b = cv2.inRange(b, 128 - prag_b, 128 + prag_b)
    mask_w = cv2.bitwise_and(mask_l, cv2.bitwise_and(mask_a, mask_b))


    #dilatare
    kernel = np.ones((3,3), np.uint8)
    mask_w = cv2.dilate(mask_w, kernel, iterations=1)
    mask_normalized = (mask_w > 0).astype(float)




    a_float = (a.astype(np.float32) - 128) / 127.0
    b_float = (b.astype(np.float32) - 128) / 127.0
    ab = np.stack([a_float, b_float], axis=-1)
    ab_reconstructed = inpaint.inpaint_biharmonic(ab, mask_normalized, channel_axis=-1)

    new_a = np.clip(ab_reconstructed[...,0]*127 + 128, 0, 255).astype(np.uint8)
    new_b = np.clip(ab_reconstructed[...,1]*127 + 128, 0, 255).astype(np.uint8)



    mask_f = mask_ww > 0
    mask_f = cv2.erode(mask_f.astype(np.uint8), kernel, iterations=1).astype(bool)
    mask_f = cv2.dilate(mask_f.astype(np.uint8), kernel, iterations=1).astype(bool)


    #adjustare cu medie
    mean_a = np.mean(a[mask_leaf])
    mean_b = np.mean(b[mask_leaf])
    f = 4
    new_a[mask_f] = np.clip(new_a[mask_f] + f*(mean_a - 128), 0, 255)
    new_b[mask_f] = np.clip(new_b[mask_f] + f*(mean_b - 128), 0, 255)


    #gauss blurr
    new_a = cv2.GaussianBlur(new_a, (3,3), 0)
    new_b = cv2.GaussianBlur(new_b, (3,3), 0)



    factor_l = 0.75
    l[mask_f] = np.clip(l[mask_f]*factor_l, 0, 255)



    merged_lab = cv2.merge([l, new_a, new_b])
    img_final = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

    img_hsv = cv2.cvtColor(img_final, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(img_hsv)
    mean_s = np.mean(s[mask_leaf])
    s[mask_f] = np.clip(mean_s, 0, 255)
    img_hsv = cv2.merge([h, s, v])
    img_final = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2BGR)

    img_out = img.copy()
    img_out[mask_f] = img_final[mask_f]
    # cv2.imshow("L", l)
    # cv2.imshow("mask_l ", mask_l)
    # cv2.imshow("mask_ww ", mask_ww)
    # cv2.imshow("mask_a", mask_a)
    # cv2.imshow("mask_b", mask_b)
    # cv2.imshow("mask w final BEFORE dilate", cv2.bitwise_and(mask_l, cv2.bitwise_and(mask_a, mask_b)))
    # cv2.imshow("mask_w AFTER dilate", mask_w)
    # cv2.imshow("mask_f (final)", mask_f.astype(np.uint8) * 255)
    # cv2.imshow("im out",cv2.cvtColor(img_out,cv2.COLOR_BGR2LAB ))
    return img_final, mask_f


def reconstruct_shadow(img):

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    mask_leaf = cv2.inRange(a, 0, 128)


    _, mask_dark = cv2.threshold(l, 20, 255, cv2.THRESH_BINARY_INV)

    mask_dark = cv2.bitwise_and(mask_dark, mask_leaf)


    mask_normalized = (mask_dark > 0).astype(float)

    a_float = (a.astype(np.float32) - 128) / 127.0
    b_float = (b.astype(np.float32) - 128) / 127.0
    ab = np.stack([a_float, b_float], axis=-1)
    ab_reconstructed = inpaint.inpaint_biharmonic(ab, mask_normalized, channel_axis=-1)

    new_a = np.clip(ab_reconstructed[..., 0] * 127 + 128, 0, 255).astype(np.uint8)
    new_b = np.clip(ab_reconstructed[..., 1] * 127 + 128, 0, 255).astype(np.uint8)


    factor_l = 2
    l[mask_dark > 0] = np.clip(l[mask_dark > 0] * factor_l, 0, 255)

    merged_lab = cv2.merge([l, new_a, new_b])
    img_final = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


    img_hsv = cv2.cvtColor(img_final, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(img_hsv)
    mean_s = np.mean(s[mask_leaf > 0])
    s[mask_dark > 0] = np.clip(mean_s, 0, 255)
    img_hsv = cv2.merge([h, s, v])
    img_final = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2BGR)


    img_out = img.copy()
    img_out[mask_dark > 0] = img_final[mask_dark > 0]

    return img_out, mask_dark,mask_leaf
