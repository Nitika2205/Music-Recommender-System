import cv2
import numpy as np
from PIL import Image  # pillow package
import os

def training():
    path = 'samples'  # Path for samples already taken

    # Ensure the cv2.face module is available
    if not hasattr(cv2, 'face'):
        raise ImportError("The 'cv2.face' module is not available in your OpenCV installation.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()  # Local Binary Patterns Histograms
    detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

    # Haar Cascade classifier is an effective object detection approach

    def images_and_labels(path):  # function to fetch the images and labels

        imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
        faceSamples = []
        ids = []

        for imagePath in imagePaths:  # to iterate particular image path

            gray_img = Image.open(imagePath).convert('L')  # convert it to grayscale
            img_arr = np.array(gray_img, 'uint8')  # creating an array

            id = int(os.path.split(imagePath)[-1].split(".")[1])
            faces = detector.detectMultiScale(img_arr)

            for (x, y, w, h) in faces:
                faceSamples.append(img_arr[y:y + h, x:x + w])
                ids.append(id)

        return faceSamples, ids

    print("Training faces. It will take a few seconds. Wait ...")

    faces, ids = images_and_labels(path)
    recognizer.train(faces, np.array(ids))

    # Ensure the directory exists
    os.makedirs('trainer', exist_ok=True)
    file_path = 'trainer/trainer.yml'

    # Save the trained model
    recognizer.save(file_path)
    print(f"Model trained and saved at {file_path}")

    with open(file_path, 'r+') as file:
        content = file.read()
        content = content.replace('old_text', 'new_text')
        file.seek(0)
        print("writting a file ")
        file.write(content)
        file.truncate()

training()
