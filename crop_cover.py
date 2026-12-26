# Cuts a book cover out of a photo.  Usage: python crop_cover.py photo.jpg book_name
import sys, os
import cv2
import numpy as np

img = cv2.imread(sys.argv[1])
if img is None:
    sys.exit("Could not open the photo. Check the file name.")
scale = 800 / max(img.shape[:2])
img = cv2.resize(img, None, fx=scale, fy=scale)

# Draw a box around the book with the mouse, then press Enter
box = cv2.selectROI("Draw a box around the book", img)
cv2.destroyAllWindows()
if box[2] == 0 or box[3] == 0:
    sys.exit("No box drawn.")

# GrabCut (graph cuts) separates the book from the background
mask = np.zeros(img.shape[:2], np.uint8)
bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
cv2.grabCut(img, mask, box, bg, fg, 5, cv2.GC_INIT_WITH_RECT)
keep = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
result = img * keep[:, :, None].astype(np.uint8)

x, y, w, h = box
os.makedirs("books", exist_ok=True)
cv2.imwrite(f"books/{sys.argv[2]}.png", result[y:y+h, x:x+w])
print("Saved to books folder")
