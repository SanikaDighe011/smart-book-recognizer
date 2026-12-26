# Smart Book Recognizer with AR

A computer vision mini project that recognizes books, tracks them live, draws a 3D cube on the cover and builds sparse 3D points from two photos.

## Files
| File | Purpose |
|---|---|
| `crop_cover.py` | Cuts out a book cover (GrabCut) |
| `recognize.py` | Identifies a book in a photo (ORB, RANSAC, homography) |
| `webcam.py` | Live recognition and tracking (Lucas-Kanade) |
| `cube.py` | Draws a 3D cube (pose estimation) |
| `points3d.py` | 3D points from two photos (structure from motion) |

## Setup
    python -m pip install opencv-python numpy matplotlib

## Run
    python crop_cover.py photo.jpg mybook
    python recognize.py test.jpg
    python webcam.py
    python cube.py
    python points3d.py view1.jpg view2.jpg

## Limitations
- Camera intrinsics are estimated, not calibrated.
- Plain or glossy covers are harder to recognize.
- The 3D reconstruction is sparse and has no real-world scale.
