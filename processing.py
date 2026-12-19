
import cv2
import numpy as np


class ImageProcessor:

    MODES = {
        "0": "Original",
        "1": "Grayscale",
        "2": "Gaussian Blur",
        "3": "Edge Detection",
        "4": "Cartoon",
        "5": "Sharpen",
        "6": "Face Pixelate",
        "7": "Negative",
        "8": "Sepia",
        "9": "Thermal",
        "a": "Adaptive Threshold",
        "f": "Sketch",
        "g": "Night Vision",
        "c": "Color Isolation",
        "l": "Line Art",
        "j": "Glitch",
    }

    def __init__(self):
        self.mode = "0"
        self.strength = 5

    def set_mode(self, key):
        if key in self.MODES:
            self.mode = key

    def increase_strength(self):
        self.strength = min(20, self.strength + 1)

    def decrease_strength(self):
        self.strength = max(1, self.strength - 1)

    def process(self, frame):
        mode = self.mode

        extra_modes = {
            "7": self.negative,
            "8": self.sepia,
            "9": self.thermal,
            "a": self.adaptive_threshold,
            "f": self.sketch,
            "g": self.night_vision,
            "c": self.color_isolation,
            "l": self.line_art,
            "j": self.glitch,
        }

        if mode in extra_modes:
            return extra_modes[mode](frame)

        if mode in ("0", "6"):
            return frame

        if mode == "1":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        if mode == "2":
            kernel = self.strength * 2 + 1
            return cv2.GaussianBlur(
                frame, (kernel, kernel), 0
            )

        if mode == "3":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(
                gray,
                40 * self.strength,
                80 * self.strength
            )
            return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

        if mode == "4":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            smooth = cv2.bilateralFilter(
                frame, 9,
                75 + self.strength * 5,
                75 + self.strength * 5
            )
            edges = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_MEAN_C,
                cv2.THRESH_BINARY,
                9, 5
            )
            edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            return cv2.bitwise_and(smooth, edges)

        if mode == "5":
            blurred = cv2.GaussianBlur(frame, (0, 0), 3)
            amount = self.strength * 0.1
            return cv2.addWeighted(
                frame, 1 + amount,
                blurred, -amount, 0
            )

        return frame

    def negative(self, frame):
        return cv2.bitwise_not(frame)

    def sepia(self, frame):
        matrix = np.array([
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189]
        ], dtype=np.float32)

        return cv2.transform(frame, matrix)

    def thermal(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    def adaptive_threshold(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        result = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11, 2
        )
        return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

    def sketch(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        inverted = cv2.bitwise_not(gray)
        blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
        inverted_blur = cv2.bitwise_not(blurred)
        result = cv2.divide(gray, inverted_blur, scale=256)
        return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

    def night_vision(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.equalizeHist(gray)
        return cv2.applyColorMap(enhanced, cv2.COLORMAP_SUMMER)

    def color_isolation(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array((35, 50, 50))
        upper = np.array((85, 255, 255))
        mask = cv2.inRange(hsv, lower, upper)
        return cv2.bitwise_and(frame, frame, mask=mask)

    def line_art(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 150)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    def glitch(self, frame):
        result = frame.copy()
        shift = min(self.strength, max(1, frame.shape[1] - 1))
        result[:, shift:, 2] = frame[:, :-shift, 2]
        result[:, :-shift, 0] = frame[:, shift:, 0]
        return result
