# pip install ultralytics opencv-python
from ultralytics import YOLO
import cv2
import numpy as np

model = YOLO('yolov8n-seg.pt') 
results = model("cameraman.jpg")
img = cv2.imread("cameraman.jpg")

result = results[0]

if result.masks is not None:
    contours_objets = result.masks.xy

    for i, contour in enumerate(contours_objets):
        contour = np.array(contour, dtype=np.int32)
        
        cv2.polylines(img, [contour], True, (0, 0, 255), 2)
    
else:
    print("Aucun objet reconnu")

cv2.imshow('Contours', img)
cv2.waitKey(0)
cv2.destroyAllWindows()