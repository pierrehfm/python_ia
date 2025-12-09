import cv2
import numpy as np

img = cv2.imread("v.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
_, threshold = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY_INV)
contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

lettres_trouvees = []

for contour in contours:
    perimetre = cv2.arcLength(contour, True)
    epsilon = 0.02 * perimetre
    approx = cv2.approxPolyDP(contour, epsilon, True)
    nb_sommets = len(approx)

    x, y, w, h = cv2.boundingRect(approx)
    ratio_aspect = float(w) / h
    
    nom_lettre = ""

    if nb_sommets == 4:
        nom_lettre = "I"

    elif nb_sommets == 6:
        nom_lettre = "L"

    elif nb_sommets == 3:
        nom_lettre = "V"
        
    elif 7 <= nb_sommets <= 8:
        if ratio_aspect > 1.2: 
            nom_lettre = "M"
        else:
            nom_lettre = "V"

    elif nb_sommets >= 10 and nb_sommets <= 14:
        nom_lettre = "X"

    elif nb_sommets > 14:
        aire_forme = cv2.contourArea(contour)
        hull = cv2.convexHull(contour)
        aire_hull = cv2.contourArea(hull)

        if aire_hull > 0:
            solidite = float(aire_forme) / aire_hull
        else:
            solidite = 0

        if solidite > 0.85:
            nom_lettre = "D"
        else:
            nom_lettre = "C"

    if nom_lettre != "":
        lettres_trouvees.append({'lettre': nom_lettre, 'x': x})

lettres_trouvees.sort(key=lambda k: k['x'])
resultat_final = "".join([item['lettre'] for item in lettres_trouvees])

print(f"Symboles détectés : {resultat_final}")