import cv2
from config import BLUR_KERNEL


class FaceBlur:

    def apply(self, frame, x, y, w, h):

        face = frame[y:y+h, x:x+w]

        if face.size == 0:
            return
        h, w = face.shape[:2]
        
        pixel_size = 15

        small = cv2.resize(
            face,
            (max(1, w // pixel_size), max(1, h // pixel_size)),
            interpolation=cv2.INTER_LINEAR
        )

        pixelated = cv2.resize(
            small,
            (w, h),
            interpolation=cv2.INTER_NEAREST
        )

        frame[y:y+h, x:x+w] = pixelated