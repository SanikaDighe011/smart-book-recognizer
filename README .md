# 📚 Smart Book Recognizer

**A Computer Vision Based Book Recognition and 3D Reconstruction System using Python and OpenCV.**

## 📖 About the Project

Smart Book Recognizer is a Python-based computer vision project designed to identify book covers, process book images, and explore 3D reconstruction using images captured from different camera positions.

The project uses image processing and feature detection techniques to analyze book images.

## 🎯 Project Objectives

- Detect and process book cover images.
- Remove unnecessary background from book covers.
- Extract important visual features from images.
- Match features between two different camera views.
- Generate a 3D point cloud from two photographs.
- Explore book recognition using a webcam.

## ✨ Project Modules

| File | Purpose |
|---|---|
| `crop_cover.py` | Select and crop a book cover from an image. |
| `cube.py` | 3D visualization module (see implementation). |
| `points3d.py` | Generate 3D points from two images. |
| `recognize.py` | Book recognition module. |
| `webcam.py` | Webcam-based image capture or processing module. |

## 🛠️ Technologies Used

- Python
- OpenCV
- NumPy
- Matplotlib
- Computer Vision
- Image Processing
- Feature Detection
- 3D Reconstruction

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd smart-book-recognizer
```

### 3. Install dependencies

```bash
python -m pip install opencv-python numpy matplotlib
```

## ▶️ How to Run

### Book Cover Cropping

```bash
python crop_cover.py RDPD.jpeg mybook
```

### 3D Reconstruction

Capture two photographs of the same stationary scene from slightly different camera positions.

Save them as:

- `view1.jpg`
- `view2.jpg`

Run:

```bash
python points3d.py view1.jpg view2.jpg
```

The program attempts to generate a 3D point cloud using feature matching and triangulation.

### Book Recognition

```bash
python recognize.py
```

### Webcam Module

```bash
python webcam.py
```

*Note: Check the individual scripts for any additional required arguments or setup.*

## 📸 Project Results

Add screenshots of:

1. Original book photograph.
2. Cropped book cover.
3. Two camera views.
4. Feature matching results.
5. 3D reconstruction output.
6. Book recognition result.

## 🚀 Future Improvements

- Improve book recognition accuracy.
- Generate more detailed 3D book models.
- Add a graphical user interface.
- Support multiple book categories.
- Improve camera calibration and reconstruction accuracy.

## 👨‍💻 Author

**Sanika Dighe**

GitHub Project: Smart Book Recognizer

## 📄 License

This project is available for educational and learning purposes. Add a suitable open-source license if you want others to reuse and modify your code.
