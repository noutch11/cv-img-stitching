import numpy as np
import cv2
import sys

def crop_black_regions(mosaic):
    # convert to grayscale for simplicity
    gray_img = cv2.cvtColor(mosaic, cv2.COLOR_BGR2GRAY)

    # making a binary mask so that pixels are either black (invalid) or white (valid)
    _, mask = cv2.threshold(gray_img, 1, 255, cv2.THRESH_BINARY)

    # must find the inital bounding rectangle
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    
    # loop to keep shrinking the rectangle until it contains no black pixels
    # counting the number white pixels until it equals w * h (total number of pixels)
    sub_mask = mask[y:y+h, x:x+w]
    while cv2.countNonZero(sub_mask) < (w * h):
        x += 1
        y += 1
        w -= 2
        h -= 2
        sub_mask = mask[y:y+h, x:x+w]
    
    return mosaic[y:y + h, x:x + w]

if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit(1)

    img1 = cv2.imread(sys.argv[1]) # Left
    img2 = cv2.imread(sys.argv[2]) # Center (reference img)
    img3 = cv2.imread(sys.argv[3]) # Right
    
    H12 = np.load(sys.argv[4])
    H32 = np.load(sys.argv[5])
    
    # creating a canvas with 3 times the width of the original size in order to fit all 3 images
    h, w = img2.shape[:2]
    canvas_w = w * 3
    canvas_h = h * 2

    # this is a translation matrix to move the images to the center of the canvas
    T = np.float32([
        [1, 0, w],
        [0, 1, h // 4],
        [0, 0, 1]
    ])

    # combining the translation with each homography
    H12_final = np.dot(T, H12)
    H32_final = np.dot(T, H32)

    # warping the images together, the reference img just gets translated
    warped_img1 = cv2.warpPerspective(img1, H12_final, (canvas_w, canvas_h))
    warped_img2 = cv2.warpPerspective(img2, T, (canvas_w, canvas_h))
    warped_img3 = cv2.warpPerspective(img3, H32_final, (canvas_w, canvas_h))

    # compositing the images
    mosaic = np.maximum(warped_img1, warped_img2)
    mosaic = np.maximum(mosaic, warped_img3)

    # artifact_free_mosaic = crop_black_regions(mosaic)

    # resize for display so it can fit my screen screen
    scale = 0.6
    width = int(mosaic.shape[1] * scale)
    height = int(mosaic.shape[0] * scale)
    resized_mosaic = cv2.resize(mosaic, (width, height), interpolation=cv2.INTER_AREA)

    cv2.namedWindow("Final Mosaic", cv2.WINDOW_NORMAL)
    cv2.imshow("Final Mosaic", resized_mosaic)
    cv2.waitKey(0)
    cv2.destroyAllWindows()