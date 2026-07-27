# FitVis — Computer Vision Gym Assistant

**Team member:** Javier Andres Elizalde

Computer Vision course project — Miami Dade College, AI Department
Professor: Desiree Dominguez

## Description

FitVis is a computer vision assistant that analyzes gym exercises from
a webcam or uploaded video and gives real-time, beginner-friendly
feedback on technique. It uses MediaPipe Pose to extract body
landmarks, calculates joint angles for squat and bicep curl, and
compares those angles against rule-based thresholds to flag common
form issues such as insufficient squat depth, torso lean, incomplete
range of motion, elbow drift, and shoulder swinging, while also
counting repetitions live. The project addresses a practical problem:
many beginner and intermediate gym users train without access to a
coach and lack immediate feedback on whether their form is safe and
effective.

## Getting started

**Requirements:** Python 3.9–3.12, a webcam (optional — video files
also work), macOS or Windows.

```bash
git clone <this-repo-url>
cd fitvis-repo
pip install -r requirements.txt
python src/fitvis.py
```

On first run, the app automatically downloads the MediaPipe pose model
(~5 MB, one time only). It then asks you to choose a webcam or a video
file, and opens a window with the live skeleton overlay and feedback.

**Controls:** `1` squat · `2` bicep curl · `r` reset rep count ·
`q` / `Esc` quit.

## Dependencies

Listed in `requirements.txt`:

- `opencv-python` — video capture, drawing, and the display window
- `mediapipe` — pose landmark detection (MediaPipe Pose Landmarker)
- `numpy` — angle/vector calculations
- `certifi` — trusted CA bundle for the model download (works around a
  common macOS SSL certificate issue)

## Repository structure

```
fitvis-repo/
├── README.md              This file
├── requirements.txt       Python dependencies
├── src/
│   └── fitvis.py           Main application
├── data/
│   └── README.md           Explains video/data sourcing (see below)
└── docs/
    ├── proposal_final.pdf              Research proposal
    └── FitVis_Midpoint_Check-In.docx   Midpoint check-in
```

## Data

This project does not use a static training dataset — it processes
live or user-supplied video at runtime. See `data/README.md` for
details on the pretrained pose model and why test video isn't
committed to this repo.

## Known limitations

As with any monocular 2D pose-estimation system, accuracy depends on
camera angle, lighting, loose clothing, and having the full body in
frame. This tool is educational and does not replace assessment by a
certified trainer. See `docs/proposal_final.pdf` for the full
literature review and scope discussion.
