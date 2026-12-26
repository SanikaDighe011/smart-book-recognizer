# Draws a 3D cube on a recognized book.  Usage: python cube.py    (press q to quit)
import cv2
import numpy as np
import webcam as w   # reuses detection and tracking from webcam.py

def draw_cube(frame, name, corners):
    # Size of the flat cover
    box = next(b[3] for b in w.books if b[0] == name).reshape(4, 2)
    bw, bh = box[2]
    flat = np.float32([[0, 0, 0], [bw, 0, 0], [bw, bh, 0], [0, bh, 0]])

    # Estimated camera values (no calibration, no lens distortion)
    h, width = frame.shape[:2]
    K = np.float32([[width, 0, width / 2], [0, width, h / 2], [0, 0, 1]])

    # Pose estimation: where is the book relative to the camera?
    ok, rvec, tvec = cv2.solvePnP(flat, corners.reshape(4, 2), K, None)
    if not ok:
        return

    # A cube in the middle of the cover; negative z points toward the camera
    s = min(bw, bh) / 2
    x, y = (bw - s) / 2, (bh - s) / 2
    base = [[x, y, 0], [x + s, y, 0], [x + s, y + s, 0], [x, y + s, 0]]
    top = [[px, py, -s] for px, py, _ in base]
    pts, _ = cv2.projectPoints(np.float32(base + top), rvec, tvec, K, None)
    pts = np.int32(pts.reshape(-1, 2))

    cv2.polylines(frame, [pts[:4]], True, (0, 255, 0), 3)
    cv2.polylines(frame, [pts[4:]], True, (0, 0, 255), 3)
    for i in range(4):
        cv2.line(frame, tuple(map(int, pts[i])), tuple(map(int, pts[i + 4])), (255, 0, 0), 3)

def main():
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
            state = w.track(old_gray, gray, state)
        if state is None or count % 30 == 0:
            state = w.detect(gray)
        if state is not None:
            draw_cube(frame, state[0], state[1])
            cv2.putText(frame, state[0], (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("AR cube (press q to quit)", frame)
        old_gray = gray
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
