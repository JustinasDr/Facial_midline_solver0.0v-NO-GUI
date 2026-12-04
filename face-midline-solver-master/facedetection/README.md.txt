# Face Midline Alignment

A Python application that automatically detects facial landmarks using MediaPipe, estimates the facial midline, and rotates facial photographs so that the facial midline is vertically aligned.

## Features

- Face detection using MediaPipe Face Landmarker
- Automatic facial landmark detection
- Facial midline estimation using Principal Component Analysis (PCA)
- Automatic image rotation to correct head roll
- Diagnostic image generation
- Designed as a foundation for orthodontic and aligner treatment planning

## Project Workflow

1. Load facial photograph
2. Detect 468 facial landmarks
3. Extract central facial landmarks
4. Estimate facial midline
5. Calculate head roll angle
6. Rotate image
7. Validate alignment
8. Save aligned image

## Example

Original image:

![Original](images/original_example.jpg)

Aligned image:

![Aligned](images/aligned_example.jpg)

## Installation


cd face-midline-alignment

pip install -r requirements.txt
```

## Run

```bash
python src/main.py
```

## Future Development

- Automatic interpupillary line detection
- Head pose estimation
- Dental midline detection
- Smile analysis
- Occlusal plane estimation
- Facial symmetry measurements
- Automatic orthodontic report generation

## Technologies

- Python
- MediaPipe
- OpenCV
- NumPy

## License

MIT License