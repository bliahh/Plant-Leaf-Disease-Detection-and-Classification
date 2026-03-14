from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
import pywt

"""
1# WAVELET:
    
    
    
    s-a folosit functia wavedec2 din biblioteca pywt->
    doc: https://pywavelets.readthedocs.io/en/latest/ref/2d-dwt-and-idwt.html
    parametrii:
        img
        wavelet = 'db4' --> Daubechies wavelet de ordin 4,ceea ce separa componentele de 
                            frecv innalta de cele de frecv joasa.
                            db4 permite multi-rezolution analysis
                            LL is the approximate image of input image it is low frequency subband so it is used for further decomposition process. 
                            LH subband extract the horizontal features of original image.
                            HL subband gives vertical features .
                            HH subband gives diagonal feature
                            nivel=2--> rezulta din LL ce va mai fi desc.
            wavelet info: https://www.mathworks.com/help/wavelet/ug/wavelet-families-additional-discussion.html?utm_source=chatgpt.com
            lh hh hl ll: www.mathworks.com/matlabcentral/answers/634054-what-are-ll-lh-hl-hh-in-dwt
        
"""
def wavelet(img):

    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (256, 256))
    img = np.float32(img)



    #coeff = (cA, (cH, cV, cD)) tuple
    coeff = pywt.wavedec2(img, wavelet='db4', level=2)

    #print(coeff)
    bands = coeff[1:]

    features = []
    #accesez direct (cHn, cVn, cDn)
    for lh, hl, hh in bands:
        #parcurg fiecare banda in parte
        for band in [lh, hl, hh]:
            #transform matrice 2D in un vector
            f = band.flatten()
            #poate indica prezenta de zone afectate
            mean = np.mean(f)
            #cat de variat sunt valoriile benzii
            std = np.std(f)
            # Uniformitate (Energy) cat de regulata este textura
            energy = np.sum(f**2)
            features.extend([mean, std, energy])

    return np.array(features, dtype=np.float32)


"""
2# GLCM 
https://it.mathworks.com/help/images/texture-analysis-using-the-gray-level-co-occurrence-matrix-glcm.html
GLCMs consider the spatial relationships of pixels. 
A GLCM characterizes image texture by counting how often pixels 
with a certain intensity value occur in a specific spatial relationship
to pixels with other intensity values.



    graycomatrix:
        https://scikit-image.org/docs/0.25.x/api/skimage.feature.html#skimage.feature.graycomatrix
        
"""

def glcm(img, mask_disease):
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


    gray = cv2.bitwise_and(gray, gray, mask=mask_disease)

    #The input image should contain integers in [0, levels-1], a se vedea link
    gray = np.uint8((gray / 256) * 8)

    #glcm_matrix va avea 8x8x1x4 ---> level x level x distances x angles
    glcm_matrix = graycomatrix(gray, distances=[1], angles=angles,levels=8, symmetric=True, normed=True)

    #print(glcm_matrix)


    features = []


    #A measure of intensity contrast between a pixel and its neighbor over the entire image.The range of values is 0 (when G is constant) to (k-1 )^2 .
    # masoara diferenta de nivel de gri intre pixelii vecini
    features.extend(graycoprops(glcm_matrix, 'contrast').flatten())


    #  cat de neuniforma este textura pe zonele afectate
    features.extend(graycoprops(glcm_matrix, 'dissimilarity').flatten())

    #Measures the spatial closeness to the diagonal of the distribution of elements in G.The range
    #of values is [0, 1], with the maximum being achieved when G is a diagonal matrix

    #cat de apropiate sunt valoriile pizelilor intre ele, homogeneity scazut pt pete
    features.extend(graycoprops(glcm_matrix, 'homogeneity').flatten())

    features.extend(graycoprops(glcm_matrix, 'energy').flatten())

    #daca val unui pixel tind sa se schimbe o data cu pixelul vecin. [-1,1]
    features.extend(graycoprops(glcm_matrix, 'correlation').flatten())

    features = np.array(features, dtype=np.float32)

    return np.array(features, dtype=np.float32)



def extract_color_features(img, mask):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    features = []
    for ch in [l, a, b]:
        vals = ch[mask > 0]
        features += [ np.mean(vals),np.std(vals),np.percentile(vals, 25),np.percentile(vals, 75)]


    return np.array(features)

def color_perc_features(img, mask):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    _, a, b = cv2.split(lab)
    val_a = a[mask > 0]
    val_b = b[mask > 0]

    #np.mean(boolean) -> va calcula procentajul
    yellow_perc = np.mean(val_b > 140)
    brown_perc = np.mean((val_a > 140) & (val_b > 140))
    black_perc = np.mean(val_b < 120)

    return np.array([yellow_perc, brown_perc, black_perc])




def shape_features(mask):

    #RETR_EXTERNAL contur extern
    #CHAIN_APPROX_SIMPLE aprox contru
    conturs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not conturs:
        return np.zeros(5)

    area = np.array([cv2.contourArea(c) for c in conturs])
    perim = np.array([cv2.arcLength(c, True) for c in conturs])
    return np.array([len(conturs),np.mean(area),np.std(area),np.mean(perim),np.sum(area)])







