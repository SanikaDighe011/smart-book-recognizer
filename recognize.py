# Finds which stored book is in a photo.  Usage: python recognize.py test.jpg
import sys, glob, os
import cv2
import numpy as np

def load(path):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not open {path}")
    scale = min(1.0, 800 / max(img.shape[:2]))
    return cv2.resize(img, None, fx=scale, fy=scale)

def prepare(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   # grayscale
    return cv2.GaussianBlur(gray, (3, 3), 0)       # linear filter: removes noise

orb = cv2.ORB_create(2000)                 # keypoint detector
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)  # compares keypoints

photo = load(sys.argv[1])
gray = prepare(photo)
kp2, des2 = orb.detectAndCompute(gray, None)
cv2.imshow("Edges", cv2.Canny(gray, 50, 150))

best_name, best_score, best_corners = "Unknown", 0, None
for path in glob.glob("books/*"):
    cover = prepare(load(path))
    kp1, des1 = orb.detectAndCompute(cover, None)
    if des1 is None or des2 is None:
        continue
    pairs = matcher.knnMatch(des1, des2, k=2)
    # Keep a match only if it is clearly better than the second choice
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 10:
        continue
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)  # alignment
    if H is None:
        continue
    score = int(inliers.sum())  # matches that agree with each other
    name = os.path.splitext(os.path.basename(path))[0]
    print(name, score)
    if score > best_score and score >= 15:
        h, w = cover.shape
        box = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        best_name, best_score = name, score
        best_corners = cv2.perspectiveTransform(box, H)

if best_corners is not None:
    cv2.polylines(photo, [np.int32(best_corners)], True, (0, 255, 0), 3)
cv2.putText(photo, best_name, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
print("Result:", best_name)
cv2.imshow("Result", photo)
cv2.waitKey(0)
cv2.destroyAllWindows()
