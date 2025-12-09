import numpy as np
import cv2

INPUT_IMAGE = "image.jpg"
GRAY_OUTPUT = "image_gray.jpg"
COLOR_OUTPUT = "image_finale_ia.jpg"

PROTOTXT = "model/colorization_deploy_v2.prototxt"
MODEL = "model/colorization_release_v2.caffemodel"
POINTS = "model/pts_in_hull.npy"

def image_to_gray(input_path, output_path):
    image = cv2.imread(input_path)
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(output_path, gray_image)
    return True

def image_to_color(input_gray_path, output_path):
    net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)
    pts = np.load(POINTS)

    class8 = net.getLayerId("class8_ab")
    conv8 = net.getLayerId("conv8_313_rh")
    pts = pts.transpose().reshape(2, 313, 1, 1)
    net.getLayer(class8).blobs = [pts.astype("float32")]
    net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]

    image = cv2.imread(input_gray_path)

    scaled = image.astype("float32") / 255.0
    lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)

    resized = cv2.resize(lab, (224, 224))
    L = cv2.split(resized)[0]
    L -= 50

    net.setInput(cv2.dnn.blobFromImage(L))
    ab = net.forward()[0, :, :, :].transpose((1, 2, 0))

    ab = cv2.resize(ab, (image.shape[1], image.shape[0]))
    L_original = cv2.split(lab)[0]
    
    colorized = np.concatenate((L_original[:, :, np.newaxis], ab), axis=2)

    colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
    colorized = np.clip(colorized, 0, 1)
    colorized = (255 * colorized).astype("uint8")

    cv2.imwrite(output_path, colorized)

if __name__ == "__main__":
    if image_to_gray(INPUT_IMAGE, GRAY_OUTPUT):
        image_to_color(GRAY_OUTPUT, COLOR_OUTPUT)