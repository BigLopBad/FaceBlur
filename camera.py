import cv2
from config import CAMERA_INDEX


class Camera:

    def __init__(self):
        self.cap = None

    def start(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX)

    def read(self):
        return self.cap.read()

    def stop(self):
        if self.cap:
            self.cap.release()