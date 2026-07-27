# Data

FitVis does not train on a static dataset. It performs pose estimation
on live or user-supplied video at runtime, so there is no dataset file
to check into this repository.

## Where the "data" actually comes from

1. **Pose model** — a pretrained MediaPipe Pose Landmarker model
   (`pose_landmarker_lite.task`) is downloaded automatically the first
   time `src/fitvis.py` runs, and cached locally. It is not stored in
   this repo. Source: Google's MediaPipe Solutions
   (https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker).

2. **Test/demo video** — short exercise clips recorded by the project
   team for testing squat and bicep curl detection. These are
   intentionally **not** committed to this public repository, in line
   with the informed-consent and privacy commitments described in the
   project proposal (see `docs/proposal_final.pdf`, Ethical
   Considerations section): participants' video should not be shared
   publicly without permission.

   If you need to reproduce testing locally, record your own short
   clip (squat or bicep curl, 10-15 seconds, side angle for squat /
   front angle for curl) and load it through the app's video-file
   option, or use the live webcam mode.
