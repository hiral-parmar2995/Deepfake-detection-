import cv2
import numpy as np


IMG_SIZE = 224


def preprocess_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read image")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    image = image.astype("float32")

    image = image / 255.0

    return image


if __name__ == "__main__":
    image = preprocess_image("../test_images/test.jpg")

    print("Image shape:", image.shape)
    print("Minimum value:", image.min())
    print("Maximum value:", image.max())