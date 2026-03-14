import cv2
from scipy.spatial.distance import cdist
import numpy as np
from generic import plot_clusters


def segment_combined(img,imgg,umbre):

    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(img_lab)
    mask_a = cv2.inRange(a, 0, 138)
    mask_b = cv2.inRange(b, 120, 255)

    mask_lab =cv2.bitwise_and(mask_b, mask_a)

    mask_init_combined=cv2.bitwise_and(umbre,mask_lab)


    kernel_cls = np.ones((9, 9), np.uint8)
    kernel_opn = np.ones((3, 3), np.uint8)
    mask_init_combined = cv2.morphologyEx(mask_init_combined, cv2.MORPH_CLOSE, kernel_cls, iterations=30)
    mask_init_combined = cv2.morphologyEx(mask_init_combined, cv2.MORPH_OPEN, kernel_opn, iterations=1)


    segmented = cv2.bitwise_and(imgg, imgg, mask=mask_init_combined)
    segmented=cv2.cvtColor(segmented, cv2.COLOR_BGR2LAB)

    l,a,b=cv2.split(segmented)
    l_n=np.full_like(l,128)
    segmented=cv2.merge([l_n,a,b])
    m,d,s=kmeans_on_segmented(segmented,2)

    return segmented, m






def kmeans_on_segmented(segmented, k=2):

    Z = segmented.reshape((-1, 3))
    Z = np.float32(Z)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)

    ret, labels, centers = cv2.kmeans(
        Z, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    labels = labels.reshape(segmented.shape[:2])
    fg_cluster = np.argmax(centers[:, 2])
    mask = np.uint8(labels == fg_cluster) * 255

    return mask, labels, centers




def segment_healthy(img, mask_leaf):

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab_pixels = lab[mask_leaf > 0].astype(np.float32)

    center_init = np.array([
        [128, 40, 128],
        [128, 140, 128],
        [128, 170, 128]

    ], dtype=np.float32)

    K = 3


    distances = cdist(lab_pixels, center_init)
    labels_init = np.argmin(distances, axis=1).reshape((-1,1)).astype(np.int32)


    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 0.01)
    _, labels, centers = cv2.kmeans(
        lab_pixels, K, labels_init, criteria, 10,
        flags=cv2.KMEANS_USE_INITIAL_LABELS
    )

    labels = labels.flatten()
    centers = centers.astype(np.float32)


    ref_a, ref_b = 40, 128
    dist_to_ref = np.sqrt((centers[:,1]-ref_a)**2 + (centers[:,2]-ref_b)**2)
    green_idx = np.argmin(dist_to_ref)


    mask_green = np.zeros_like(mask_leaf, dtype=np.uint8)
    mask_green[mask_leaf > 0] = (labels == green_idx).astype(np.uint8) * 255


    seg_green = cv2.bitwise_and(img, img, mask=mask_green)

    #plot_clusters(pixels=lab_pixels,labels=labels,centers=centers,K=K,green_idx=green_idx)

    return mask_green


def segment_brown(img, mask_leaf):



    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    lower_brown = np.array([10, 0, 20])
    upper_brown = np.array([30, 255, 200])
    mask_brown = cv2.inRange(hsv, lower_brown, upper_brown)

    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 50])
    mask_black = cv2.inRange(hsv, lower_black, upper_black)

    mask_combined = cv2.bitwise_or(mask_brown, mask_black)


    mask_combined = cv2.bitwise_and(mask_combined, mask_leaf)

    #cv2.imshow("brooown",mask_combined)

    return mask_combined

