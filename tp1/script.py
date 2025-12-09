# Pour pouvoir executer le script, il faut installer opencv et numpy : pip install opencv-python numpy 

import cv2
import numpy as np

img = cv2.imread("test.webp")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
_, threshold = cv2.threshold(blurred, 240, 255, cv2.THRESH_BINARY_INV)
contours, _ = cv2.findContours(threshold, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

for contour in contours: 
    epsilon = 0.02 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    nb_sommets = len(approx)

    if nb_sommets == 3:
        nom_forme = "Triangle"
    elif nb_sommets == 4:
        nom_forme = "Carre"
    else :
        nom_forme = "Rond"

print(f"Forme détectée : {nom_forme}")