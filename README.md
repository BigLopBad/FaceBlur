# FaceBlur

A real-time computer vision and image processing application built with Python, OpenCV, and MediaPipe.

FaceBlur started as a real-time face pixelation tool and evolved into a multi-mode image processing application with interactive visual effects and face detection.

## Features

### Image Processing Modes

| Key | Mode | Description |
|---|---|---|
| `0` | Original | Original camera feed |
| `1` | Grayscale | Convert image to grayscale |
| `2` | Gaussian Blur | Smooth image using Gaussian filtering |
| `3` | Edge Detection | Detect image edges using Canny |
| `4` | Cartoon | Cartoon-style image effect |
| `5` | Sharpen | Enhance image sharpness |
| `6` | Face Pixelate | Pixelate detected faces |
| `7` | Negative | Invert image colors |
| `8` | Sepia | Apply a vintage color effect |
| `9` | Thermal | Apply a thermal color map |
| `A` | Adaptive Threshold | Separate image regions using adaptive thresholding |
| `F` | Sketch | Convert image into a pencil sketch |
| `G` | Night Vision | Apply a night-vision-inspired effect |
| `C` | Color Isolation | Highlight a selected color range |
| `L` | Line Art | Extract image outlines |
| `J` | Glitch | Apply a digital glitch effect |

### Controls

| Key | Action |
|---|---|
| `0–9` | Select processing mode |
| `A–J` | Select additional processing modes |
| `+` / `-` | Adjust processing strength |
| `S` | Save the processed frame |
| `Q` / `ESC` | Exit application |

### Additional Features

- Real-time face detection using MediaPipe.
- Live camera processing with OpenCV.
- FPS and detected face count display.
- Adjustable processing strength.
- Processed image capture.
- Multiple visual effects without requiring additional AI models.

## Tech Stack

- Python
- OpenCV
- NumPy
- MediaPipe

## Installation

Clone the repository:

```bash
git clone https://github.com/BigLopBad/FaceBlur.git
cd FaceBlur
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the application:

```bash
python main.py
```

The application opens the webcam and starts real-time image processing.

Use the keyboard shortcuts to switch between processing modes and adjust their intensity.

## Captures

Processed frames are saved in the `captures/` directory.

The directory is created automatically when the first image is saved.

## Project Structure

```text
FaceBlur/
│
├── main.py
├── processing.py
├── camera.py
├── detector.py
├── blur.py
├── config.py
├── fps.py
├── logger.py
├── requirements.txt
├── captures/
└── README.md
```

## Notes

- A working webcam is required.
- Face detection and pixelation are handled using MediaPipe and OpenCV.
- Some processing modes are CPU-based and their performance depends on camera resolution and hardware.
- The project is designed for real-time experimentation with classical image processing techniques.

## License

No license has been specified yet.
