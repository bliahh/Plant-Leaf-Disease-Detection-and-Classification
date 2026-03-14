import os
import cv2
import joblib
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
import preprocesare as preproc
import segmentare
from postproc import glcm, wavelet, extract_color_features, shape_features, color_perc_features
from segmentare import segment_brown
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

def run_maiin_Grid():
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    exts = (".jpg", ".jpeg", ".png", ".bmp")

    images, labels = [], []
    class_names = sorted(os.listdir(data_dir))

    # Etichetez fiecare clasa
    for cls_idx, cls in enumerate(class_names):
        cls_path = os.path.join(data_dir, cls)
        if not os.path.isdir(cls_path):
            continue

        for f in os.listdir(cls_path):
            if f.lower().endswith(exts):
                images.append(os.path.join(cls_path, f))
                labels.append(cls_idx)

    X_total, y_total = [], []

    for idx, filepath in enumerate(images):
        img = cv2.imread(filepath)
        if img is None:
            continue
        img = cv2.resize(img, (256, 256))

        # PREPROCESARE
        pre, mask = preproc.preprocesare(img)

        # SEGMENTARE
        segmented, mask_bkg = segmentare.segment_combined(pre, img, mask)
        final = cv2.bitwise_and(img, img, mask=mask_bkg)

        m_gr = segmentare.segment_healthy(final, mask_bkg)
        m_disease = cv2.bitwise_and(mask_bkg, cv2.bitwise_not(m_gr))

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        mask_shadow = cv2.inRange(v, 0, 50)
        mask_shadow_inv = cv2.bitwise_not(mask_shadow)

        m_disease_clean = cv2.bitwise_and(m_disease, mask_shadow_inv)
        mask_brown_clean = segment_brown(img, mask_leaf=mask_shadow_inv)
        mask_disease_final = cv2.bitwise_or(mask_brown_clean, m_disease_clean)

        # FEATURE EXTRACTION
        feats_glcm = glcm(img, mask_disease_final)
        feats_wavelet = wavelet(img)
        feats_lab = extract_color_features(img, mask_disease_final)
        feats_ratio = color_perc_features(img, mask_disease_final)
        feats_shape = shape_features(mask_disease_final)

        feats = np.hstack([feats_glcm, feats_wavelet, feats_lab, feats_ratio, feats_shape])

        X_total.append(feats)
        y_total.append(labels[idx])

        cv2.imshow("Affected", cv2.bitwise_and(img, img, mask=mask_disease_final))
        cv2.waitKey(1)

    cv2.destroyAllWindows()

    X_total = np.array(X_total)
    y_total = np.array(y_total)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_total, y_total, test_size=0.1, random_state=42, stratify=y_total
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.111, random_state=42, stratify=y_trainval
    )

    # SCALARE
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # PCA
    pca = PCA(n_components=0.95)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_val_pca = pca.transform(X_val_scaled)

    param_grid = {'C': [0.1, 1, 10, 100, 1000],'gamma': [0.001, 0.01, 0.05,0.1, 1]}



    svm_model = SVC(kernel='rbf', probability=True)
    grid_search = GridSearchCV(
        estimator=svm_model,
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        verbose=2,
        n_jobs=-1
    )

    grid_search.fit(X_train_pca, y_train)
    best_svm = grid_search.best_estimator_

    val_acc = best_svm.score(X_val_pca, y_val)
    print(f"acc: {val_acc*100:.2f}%")
    print("param:", grid_search.best_params_)

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_svm, "models/svm_model.pkl")
    joblib.dump(pca, "models/pca_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(class_names, "models/class_names.pkl")

    print("salvareee")


def run_maiin():

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    exts = (".jpg", ".jpeg", ".png", ".bmp")


    images, labels = [], []



    class_names = sorted(os.listdir(data_dir))


    #etichetez fiecare clasa
    for cls_idx, cls in enumerate(class_names):
        #contruiesc cale completa
        cls_path = os.path.join(data_dir, cls)
        #daca nu e o clasa valida
        if not os.path.isdir(cls_path):
            continue

        #listeaza toate fisiere din folder
        for f in os.listdir(cls_path):
            #daca este o imagine acceptata
            if f.lower().endswith(exts):
                #adaug imaginea
                images.append(os.path.join(cls_path, f))
                #adaug eticheta
                labels.append(cls_idx)

    X_total, y_total = [], []

    for idx, filepath in enumerate(images):
        img = cv2.imread(filepath)
        if img is None:
            continue
        img = cv2.resize(img, (256, 256))


        #PREPROCESARE
        pre, mask = preproc.preprocesare(img)

        #SEGMENTARE
        segmented, mask_bkg = segmentare.segment_combined(pre, img, mask)
        final = cv2.bitwise_and(img, img, mask=mask_bkg)

        m_gr = segmentare.segment_healthy(final, mask_bkg)
        m_disease = cv2.bitwise_and(mask_bkg, cv2.bitwise_not(m_gr))

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        mask_shadow = cv2.inRange(v, 0, 50)
        mask_shadow_inv = cv2.bitwise_not(mask_shadow)

        m_disease_clean = cv2.bitwise_and(m_disease, mask_shadow_inv)
        mask_brown_clean = segment_brown(img, mask_leaf=mask_shadow_inv)
        mask_disease_final = cv2.bitwise_or(mask_brown_clean, m_disease_clean)


        #FEAT EXTRACTION
        feats_glcm = glcm(img, mask_disease_final)
        feats_wavelet = wavelet(img)
        feats_lab = extract_color_features(img, mask_disease_final)
        feats_ratio = color_perc_features(img, mask_disease_final)
        feats_shape = shape_features(mask_disease_final)

        feats = np.hstack([feats_glcm, feats_wavelet, feats_lab, feats_ratio, feats_shape])

        #FEATS+ETICHETA
        X_total.append(feats)
        y_total.append(labels[idx])


        cv2.imshow("Affected", cv2.bitwise_and(img, img, mask=mask_disease_final))
        cv2.waitKey(1)

    X_total = np.array(X_total)
    y_total = np.array(y_total)


    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_total, y_total, test_size=0.1, random_state=42, stratify=y_total
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.111, random_state=42, stratify=y_trainval
    )

    #un sample x pe scaler este calculat ca (x-u)/sigm
    scaler = StandardScaler()

    #media si std pentru fiecare coloana
    X_train_scaled = scaler.fit_transform(X_train)
    #foloseste medie dev din train
    X_val_scaled = scaler.transform(X_val)

    #https://www.geeksforgeeks.org/machine-learning/implementing-pca-in-python-with-scikit-learn/
    #se reduce dimensiunea datelor pastrand cat mai multa info
    # 0.95 pastreaza 95 la suta informatie
    pca = PCA(n_components=0.95)


    #fit_transform ---> antrenare
    #transform ---> ruleaza pe antrenare
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_val_pca = pca.transform(X_val_scaled)

    svm_model = SVC(kernel='rbf', C=10, gamma=0.05, probability=True)

    svm_model.fit(X_train_pca, y_train)

    val_acc = svm_model.score(X_val_pca, y_val)
    print(f"validation accuracy: {val_acc*100:.2f}%")

    os.makedirs("models", exist_ok=True)
    joblib.dump(svm_model, "models/svm_model.pkl")
    joblib.dump(pca, "models/pca_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(class_names, "models/class_names.pkl")

    cv2.destroyAllWindows()
    print("am salvat modelele!!! YUPPI {'v'}")







# def analize():
#
#     s=0;
#     n=0;
#     data_dir_img = os.path.join(os.path.dirname(__file__), "data_img")
#     data_dir_gt  = os.path.join(os.path.dirname(__file__), "data_gt")
#
#     exts = (".jpg", ".jpeg", ".png", ".bmp")
#
#     # Lista de imagini
#     images = [f for f in os.listdir(data_dir_img) if f.lower().endswith(exts)]
#     images.sort()
#
#     if not images:
#         print("Nu exista imagini ")
#         return
#
#     index = 0
#     total = len(images)
#
#     while index < total:
#
#         start=time.time();
#         filename = images[index]
#
#         filepath_img = os.path.join(data_dir_img, filename)
#         img = cv2.imread(filepath_img)
#         if img is None:
#             print(f"Nu pot citi {filename}")
#             index += 1
#             continue
#
#         filepath_gt = os.path.join(data_dir_gt, filename)
#         mask_gt = cv2.imread(filepath_gt, cv2.IMREAD_GRAYSCALE)
#         if mask_gt is None:
#             print(f"Nu pot citi masca pentru {filename}")
#             index += 1
#             continue
#
#         img = cv2.resize(img, (256, 256))
#         mask_gt = cv2.resize(mask_gt, (256, 256))
#
#         print(f"[{index + 1}/{total}] Se proceseaza: {filename}")
#         cv2.imshow("img",img)
#         pre, mask_leaf = preproc.preprocesare(img)
#
#         st=time.time()
#         segmented, mask_bkg = kmean.segment_combined(pre, img, mask_leaf)
#         mask_green = kmean.segment_healthy(segmented, mask_bkg)
#
#         cv2.imshow("mask", mask_bkg)
#         cv2.imshow("gt", mask_gt)
#         sto=time.time()
#         print(f"Timp segmentare segm: {st - sto:.4f} s")
#
#         # Convertim mastile la 0 și 1
#         y_true = (mask_gt > 0).astype(np.uint8)
#         y_pred = (mask_bkg > 0).astype(np.uint8)  
#
#         # IOU
#         iou_score = generic.compute_iou(y_true, y_pred)
#         print(f"IOU: {iou_score:.4f}")
#
#         # Dice
#         dice_score = generic.compute_dice(y_true, y_pred)
#         print(f"Dice: {dice_score:.4f}")
#
#         # Precision
#         prec = generic.precision(y_true, y_pred)
#         print(f"Precision: {prec:.4f}")
#
#         # Recall
#         rec = generic.recall(y_true, y_pred)
#         print(f"Recall: {rec:.4f}")
#
#         # Accuracy
#         acc = generic.accuracy(y_true, y_pred)
#         print(f"Accuracy: {acc:.4f}")
#         end=time.time()
#         print(f"Timp segmentare healthy: {start - end:.4f} s")
#         key = cv2.waitKey(0)
#         if key == ord('0') or key == ord('q'):
#             break
#         index += 1
#
#     cv2.destroyAllWindows()
#
def test_model(test_dir="test_img"):
    svm_model = joblib.load("models/svm_model.pkl")
    pca = joblib.load("models/pca_model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    class_names = sorted([d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))])


    X_true, X_pred = [], []

    for cls_idx, cls in enumerate(class_names):
        cls_path = os.path.join(test_dir, cls)
        for f in os.listdir(cls_path):
            if not f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                continue
            filepath = os.path.join(cls_path, f)
            img = cv2.imread(filepath)
            if img is None:
                continue
            img = cv2.resize(img, (256, 256))

            pre, mask = preproc.preprocesare(img)
            segmented, mask_bkg = segmentare.segment_combined(pre, img, mask)
            final = cv2.bitwise_and(img, img, mask=mask_bkg)
            m_gr = segmentare.segment_healthy(final, mask_bkg)
            m_disease = cv2.bitwise_and(mask_bkg, cv2.bitwise_not(m_gr))
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            v = hsv[:, :, 2]
            mask_shadow = cv2.inRange(v, 0, 50)
            mask_shadow_inv = cv2.bitwise_not(mask_shadow)
            m_disease_clean = cv2.bitwise_and(m_disease, mask_shadow_inv)
            mask_brown_clean = segment_brown(img, mask_leaf=mask_shadow_inv)
            mask_disease_final = cv2.bitwise_or(mask_brown_clean, m_disease_clean)

            feats_glcm = glcm(img, mask_disease_final)
            feats_wavelet = wavelet(img)
            feats_lab = extract_color_features(img, mask_disease_final)
            feats_ratio = color_perc_features(img, mask_disease_final)
            feats_shape = shape_features(mask_disease_final)
            feats = np.hstack([feats_glcm, feats_wavelet, feats_lab, feats_ratio, feats_shape])


            print(feats)


            feats_scaled = scaler.transform([feats])
            feats_pca = pca.transform(feats_scaled)

            probs = svm_model.predict_proba(feats_pca)[0]
            pred_idx = np.argmax(probs)
            pred_class = class_names[pred_idx]
            confidence = probs[pred_idx]

            X_true.append(cls_idx)
            X_pred.append(pred_idx)

            cv2.putText(img, f"{pred_class} ({confidence*100:.1f}%)", (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imshow("Prediction", img)
            key = cv2.waitKey(1)
            if key == ord('q') or key == ord('0'):
                break

    cv2.destroyAllWindows()

    X_true = np.array(X_true)
    X_pred = np.array(X_pred)

    acc = accuracy_score(X_true, X_pred)
    prec = precision_score(X_true, X_pred, average='weighted', zero_division=0)
    rec = recall_score(X_true, X_pred, average='weighted', zero_division=0)
    f1 = f1_score(X_true, X_pred, average='weighted', zero_division=0)

    print(f"Accuracy (ponderat): {acc*100:.2f}%")
    print(f"Precision (ponderat): {prec*100:.2f}%")
    print(f"Recall (ponderat): {rec*100:.2f}%")
    print(f"F1-score (ponderat): {f1*100:.2f}%")

    cm = confusion_matrix(X_true, X_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.show()
    report = classification_report(X_true, X_pred, target_names=class_names, zero_division=0)
    print("Metrici pt fiecare clasa:")
    print(report)




def predict(test_dir="test"):


    svm_model = joblib.load("models/svm_model.pkl")
    pca = joblib.load("models/pca_model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    class_names = ["blight", "healthy", "mold", "powdery_mildew", "yellow_leaf_curl"]

    exts = (".jpg", ".jpeg", ".png", ".bmp")
    test_images = [os.path.join(test_dir, f) for f in os.listdir(test_dir) if f.lower().endswith(exts)]

    if not test_images:
        print("Nu exista imagini în folderul test/")
        return

    for idx, filepath in enumerate(test_images):
        img = cv2.imread(filepath)
        if img is None:
            continue
        img = cv2.resize(img, (256, 256))
        cv2.imshow("img",img)


        #PREPROCESARE
        pre, mask = preproc.preprocesare(img)

        #SEGMENTARE
        segmented, mask_bkg = segmentare.segment_combined(pre, img, mask)
        final = cv2.bitwise_and(img, img, mask=mask_bkg)
        m_gr = segmentare.segment_healthy(final, mask_bkg)
        m_disease = cv2.bitwise_and(mask_bkg, cv2.bitwise_not(m_gr))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]
        mask_shadow = cv2.inRange(v, 0, 50)
        mask_shadow_inv = cv2.bitwise_not(mask_shadow)
        m_disease_clean = cv2.bitwise_and(m_disease, mask_shadow_inv)
        mask_brown_clean = segment_brown(img, mask_leaf=mask_shadow_inv)
        mask_disease_final = cv2.bitwise_or(mask_brown_clean, m_disease_clean)

        #FEATURE EXTR
        feats_glcm = glcm(img, mask_disease_final)
        feats_wavelet = wavelet(img)
        feats_lab = extract_color_features(img, mask_disease_final)
        feats_ratio = color_perc_features(img, mask_disease_final)
        feats_shape = shape_features(mask_disease_final)

        #hstack horizontal stack -> vect 1d
        feats = np.hstack([feats_glcm, feats_wavelet, feats_lab, feats_ratio, feats_shape])

        #4print(feats)

        feats_scaled = scaler.transform([feats])
        feats_pca = pca.transform(feats_scaled)


        #print(feats_scaled)

        #print(feats_pca)



        #extrage tot vectorul de prob output e lista de liste
        probs = svm_model.predict_proba(feats_pca)[0]
        #print(svm_model.predict_proba(feats_pca))

        pred_idx = np.argmax(probs)
        pred_class = class_names[pred_idx]
        confidence = probs[pred_idx]

        cv2.putText(img, f"{pred_class} ({confidence*100:.1f}%)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow("Prediction", img)

        print(f"{idx + 1}/{len(test_images)}: {os.path.basename(filepath)} -> {pred_class} ({confidence*100:.1f}%)")
        for cls, p in zip(class_names, probs):
            print(f"   {cls}: {p*100:.2f}%")
        print("-"*50)

        key = cv2.waitKey(0)
        if key == ord('q') or key == ord('0'):
            break

    cv2.destroyAllWindows()



if __name__ == "__main__":
    #run_maiin_Grid()
    #test_model()
    predict(test_dir='Test')
    #run_maiin()