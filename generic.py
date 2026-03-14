
import matplotlib.pyplot as plt

def normalize_for_display(img):
    img = img - np.min(img)
    img = img / np.max(img) * 255.0
    return np.uint8(img)


def plot_histogram_lab(lab_pixels):

    # if lab_pixels.ndim == 3:
    #     lab_pixels = lab_pixels.reshape(-1, 3)
    #
    # plt.figure(figsize=(10, 5))
    # plt.title("Histogram")
    # colors = ('black', 'green', 'blue')
    # labels = ('L', 'A', 'B')
    #
    # for i, col in enumerate(colors):
    #     hist, _ = np.histogram(lab_pixels[:, i], bins=256, range=(0, 256))
    #     #plt.plot(hist, color=col, label=labels[i])
    #
    # plt.xlim([0, 256])
    # plt.legend()
    # plt.show()
    pass


def plot_percentage(mask_health,mask_affected):
    health = np.sum(mask_health == 255)
    affected = np.sum(mask_affected == 255)
    total=health+affected
    health_percentage = health/total*100
    affected_percentage = affected/total*100
    labels = ['Healthy', 'Affected']
    colors = ['green', 'red']
    plt.figure(figsize=(6, 6))
    plt.pie([affected,health], labels=labels, autopct='%1.1f%%', colors=colors)
    plt.title("HEALTHY AND AFFECTED")
    plt.show()

def plot_clusters(pixels, labels, centers, K, green_idx):

    # fig = plt.figure(figsize=(10, 7))
    # ax = fig.add_subplot(111, projection="3d")
    #
    # for i in range(K):
    #     cluster_pts = pixels[labels == i]
    #     alpha = 1.0
    #     if i == green_idx:
    #
    #         color = 'green'
    #
    #     else:
    #         color = 'red'
    #
    #     ax.scatter(cluster_pts[:, 0], cluster_pts[:, 1], cluster_pts[:, 2],
    #                s=5, c=color, alpha=alpha, label="health" if i==green_idx else "disease")
    #
    #
    # ax.set_xlabel("L")
    # ax.set_ylabel("A")
    # ax.set_zlabel("B")
    # ax.set_title("Distributie pixeli")
    # ax.legend()
    # plt.show()
    pass



def compute_iou(y_true, y_pred):

    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)

    intersection = np.logical_and(y_true, y_pred).sum()
    union = np.logical_or(y_true, y_pred).sum()

    if union == 0:
        return 1.0

    return intersection/union


def compute_dice(y_true, y_pred):
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)

    intersection = np.logical_and(y_true, y_pred).sum()
    total_pixels = y_true.sum() + y_pred.sum()

    if total_pixels == 0:
        return 1.0

    return 2 * intersection/total_pixels


import numpy as np


def precision(y_true, y_pred):
    TP = np.logical_and(y_true == 1, y_pred == 1).sum()
    FP = np.logical_and(y_true == 0, y_pred == 1).sum()

    if TP + FP == 0:
        return 1.0

    return TP / (TP + FP)


def recall(y_true, y_pred):
    TP = np.logical_and(y_true == 1, y_pred == 1).sum()
    FN = np.logical_and(y_true == 1, y_pred == 0).sum()

    if TP + FN == 0:
        return 1.0

    return TP / (TP + FN)


def accuracy(y_true, y_pred):
    TP = np.logical_and(y_true == 1, y_pred == 1).sum()
    TN = np.logical_and(y_true == 0, y_pred == 0).sum()
    FP = np.logical_and(y_true == 0, y_pred == 1).sum()
    FN = np.logical_and(y_true == 1, y_pred == 0).sum()

    total = TP + TN + FP + FN
    if total == 0:
        return 1.0

    return (TP+TN) / total
