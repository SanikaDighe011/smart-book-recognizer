# Live book recognition with tracking.  Usage: python webcam.py    (press q to quit)
import glob, os, sys
import cv2
import numpy as np

orb = cv2.ORB_create(1500)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

# Read all saved covers once
books = []
for path in glob.glob("books/*"):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
    s = min(1.0, 500 / max(img.shape))
    img = cv2.resize(img, None, fx=s, fy=s)
    kp, des = orb.detectAndCompute(img, None)
    if des is not None:
        h, w = img.shape
        box = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        books.append((os.path.splitext(os.path.basename(path))[0], kp, des, box))

def detect(gray):
    """Search for every book. Returns name, corners and matching points."""
    kp2, des2 = orb.detectAndCompute(gray, None)
    best, score = None, 14
    if des2 is None:
        return best
    for name, kp, des, box in books:
        pairs = matcher.knnMatch(des, des2, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) < 15:
            continue
        src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is not None and int(mask.sum()) > score:
            score = int(mask.sum())
            best = (name, cv2.perspectiveTransform(box, H), dst[mask.ravel() == 1])
    return best

def track(old_gray, gray, state):
    """Follow the points with Lucas-Kanade optical flow. Returns None if lost."""
    name, corners, points = state
    new, ok, _ = cv2.calcOpticalFlowPyrLK(old_gray, gray, points, None)
    old, new = points[ok.ravel() == 1], new[ok.ravel() == 1]
    if len(new) < 15:
        return None
    H, mask = cv2.findHomography(old, new, cv2.RANSAC, 3.0)
    if H is None or int(mask.sum()) < 15:
        return None
    return name, cv2.perspectiveTransform(corners, H), new[mask.ravel() == 1]

def main():
    if not books:
        sys.exit("No covers found. Run this inside the book_project folder.")
    camera = cv2.VideoCapture(0)
    state, old_gray, count = None, None, 0
    while True:
        ok, frame = camera.read()
        if not ok:
            print("Could not read the webcam.")
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        count += 1
        if state is not None:
            state = track(old_gray, gray, state)
        # Search when nothing is tracked, and recheck now and then to remove drift
        if state is None or count % 30 == 0:
            state = detect(gray)
        label = "Unknown"
        if state is not None:
            label = state[0]
            cv2.polylines(frame, [np.int32(state[1])], True, (0, 255, 0), 3)
        cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("Book recognizer (press q to quit)", frame)
        old_gray = gray
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
