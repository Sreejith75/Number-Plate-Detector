# Number Plate Detector

A real-time vehicle number plate detector built with Python and OpenCV. It watches a live camera feed, finds number plates, and saves both the full frame and an enhanced crop of each plate, organized by date and vehicle.

## How it works

1. Reads frames from the webcam (`cv2.VideoCapture(0)`).
2. Converts each frame to grayscale and detects plates with a **Haar cascade** classifier.
3. Ignores small detections (area under 500 px) to cut false positives.
4. For each vehicle, captures **5 shots**, two seconds apart:
   - the raw frame
   - a cropped plate image, enhanced with **histogram equalization** for readability
5. Saves images in the background with a thread pool so the video stays smooth.

Captured images are stored like this:

```
plates/
└── 2024-09-21/
    └── vehicle_0/
        ├── raw_image/              scanned_img_<time>_<n>.jpg
        └── cropped_number_plate/   plate_img_<time>_<n>.jpg
```

## Run it

```bash
pip install -r requirements.txt
python number_plate_detector.py
```

Press **q** to quit.

## Experiments

The `experiments/` folder holds earlier work toward a custom-trained detector:

- `label_img.ipynb` extracts frames from a sample video for labeling
- `Modeling/` holds the extracted frames and their YOLO-format labels (class: `number_plate`)
- `best.pt` is the model trained on that data
- `Number_Plate_Detection.ipynb` is the original prototype notebook

## Next steps

- Read the plate text with OCR
- Swap the Haar cascade for the custom-trained model in `experiments/`

## Built with

Python · OpenCV · Haar cascades · concurrent.futures
