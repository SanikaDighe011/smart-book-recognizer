
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------
# 1. Load images
# ---------------------------------

def load(path):

    img = cv2.imread(path)

    if img is None:
        sys.exit(f"Could not open image: {path}")

    return img


# ---------------------------------
# 2. Reconstruct 3D points
# ---------------------------------

def reconstruct(img1, img2):

    # Make both images the same size
    h = min(img1.shape[0], img2.shape[0])
    w = min(img1.shape[1], img2.shape[1])

    def center_crop(img):

        y = (img.shape[0] - h) // 2
        x = (img.shape[1] - w) // 2

        return img[y:y+h, x:x+w]

    img1 = center_crop(img1)
    img2 = center_crop(img2)

    # Resize images
    scale = min(1.0, 1200 / max(h, w))

    img1 = cv2.resize(img1, None, fx=scale, fy=scale)
    img2 = cv2.resize(img2, None, fx=scale, fy=scale)

    # Convert to grayscale
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # ---------------------------------
    # 3. SIFT feature detection
    # ---------------------------------

    sift = cv2.SIFT_create()

    kp1, d1 = sift.detectAndCompute(g1, None)
    kp2, d2 = sift.detectAndCompute(g2, None)

    if d1 is None or d2 is None:
        sys.exit("No features detected.")

    print("Features in image 1:", len(kp1))
    print("Features in image 2:", len(kp2))

    # ---------------------------------
    # 4. Feature matching
    # ---------------------------------

    matcher = cv2.BFMatcher()

    pairs = matcher.knnMatch(d1, d2, k=2)

    good = [
        p[0] for p in pairs
        if len(p) == 2 and
        p[0].distance < 0.75 * p[1].distance
    ]

    print("Good matches:", len(good))

    if len(good) < 20:
        sys.exit("Too few matches. Retake photos.")

    p1 = np.float64([
        kp1[m.queryIdx].pt for m in good
    ])

    p2 = np.float64([
        kp2[m.trainIdx].pt for m in good
    ])

    # ---------------------------------
    # 5. Camera matrix
    # ---------------------------------

    height, width = g1.shape

    f = max(height, width)

    K = np.float64([
        [f, 0, width / 2],
        [0, f, height / 2],
        [0, 0, 1]
    ])

    # ---------------------------------
    # 6. Fundamental Matrix
    # ---------------------------------

    F, mask = cv2.findFundamentalMat(
        p1,
        p2,
        cv2.FM_RANSAC,
        2.0,
        0.999
    )

    if F is None or F.shape != (3, 3) or mask is None:
        sys.exit("Fundamental Matrix estimation failed.")

    inliers = mask.ravel() > 0

    print(
        "Fundamental Matrix inliers:",
        np.count_nonzero(inliers)
    )

    p1 = p1[inliers]
    p2 = p2[inliers]

    if len(p1) < 8:
        sys.exit("Not enough reliable matching points.")

    # ---------------------------------
    # 7. Essential Matrix
    # ---------------------------------

    E = K.T @ F @ K

    U, S, Vt = np.linalg.svd(E)

    if np.linalg.det(U @ Vt) < 0:
        Vt = -Vt

    s = (S[0] + S[1]) / 2

    if not np.isfinite(s) or s < 1e-10:
        sys.exit("Invalid Essential Matrix.")

    E = U @ np.diag([s, s, 0]) @ Vt

    # ---------------------------------
    # 8. Recover camera pose
    # ---------------------------------

    try:

        _, R, t, pose_mask = cv2.recoverPose(
            E,
            p1,
            p2,
            K
        )

    except cv2.error as e:

        sys.exit("Camera pose recovery failed: " + str(e))

    keep = pose_mask.ravel() > 0

    p1 = p1[keep]
    p2 = p2[keep]

    print("Pose inliers:", len(p1))

    if len(p1) < 8:
        sys.exit("Too few points for triangulation.")

    # ---------------------------------
    # 9. Triangulation
    # ---------------------------------

    P1 = K @ np.hstack([
        np.eye(3),
        np.zeros((3, 1))
    ])

    P2 = K @ np.hstack([
        R,
        t
    ])

    X = cv2.triangulatePoints(
        P1,
        P2,
        p1.T,
        p2.T
    )

    # Convert homogeneous coordinates
    X = (X[:3] / X[3]).T

    # ---------------------------------
    # 10. Remove invalid points
    # ---------------------------------

    valid = np.isfinite(X).all(axis=1)
    valid &= X[:, 2] > 0

    X = X[valid]
    p1 = p1[valid]

    if len(X) < 8:
        sys.exit("Too few valid 3D points.")

    # Remove extreme depth values
    median_z = np.median(X[:, 2])

    ok = X[:, 2] < 5 * median_z

    X = X[ok]
    p1 = p1[ok]

    if len(X) < 8:
        sys.exit("Too few points after filtering.")

    # ---------------------------------
    # 11. Extract point colours
    # ---------------------------------

    colours = []

    for x, y in p1:

        x = int(np.clip(x, 0, img1.shape[1] - 1))
        y = int(np.clip(y, 0, img1.shape[0] - 1))

        colour = img1[y, x][::-1] / 255.0

        colours.append(colour)

    return X, colours


# ---------------------------------
# 12. Main function
# ---------------------------------

def main():

    if len(sys.argv) != 3:

        sys.exit(
            "Usage: python points3d.py view1.jpeg view2.jpeg"
        )

    img1 = load(sys.argv[1])
    img2 = load(sys.argv[2])

    X, colours = reconstruct(img1, img2)

    print("\n3D reconstruction completed!")
    print("Total 3D points:", len(X))

    # ---------------------------------
    # 13. Display 3D scatter plot
    # ---------------------------------

    fig = plt.figure(figsize=(10, 7))

    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        X[:, 0],
        X[:, 2],
        -X[:, 1],
        c=colours,
        s=5
    )

    ax.set_xlabel("Left-Right")
    ax.set_ylabel("Depth")
    ax.set_zlabel("Up-Down")

    ax.set_title("3D Book Reconstruction")

    plt.tight_layout()

    plt.show()


# ---------------------------------
# Run program
# ---------------------------------

if __name__ == "__main__":
    main()
