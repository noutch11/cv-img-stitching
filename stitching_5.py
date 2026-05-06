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
    if len(sys.argv) != 10:
        sys.exit(1)

    img1 = cv2.imread(sys.argv[1]) # Left Outer
    img2 = cv2.imread(sys.argv[2]) # Left Inner
    img3 = cv2.imread(sys.argv[3]) # Center (reference img)
    img4 = cv2.imread(sys.argv[4]) # Right Inner
    img5 = cv2.imread(sys.argv[5]) # Right Outer
    
    H12 = np.load(sys.argv[6])
    H23 = np.load(sys.argv[7])
    H43 = np.load(sys.argv[8])
    H54 = np.load(sys.argv[9])
    
    # chaining homographies to map outer images to the center reference
    H13 = np.dot(H23, H12)
    H53 = np.dot(H43, H54)

    # creating a canvas with 5 times the width of the original size in order to fit all 5 images
    h, w = img3.shape[:2]
    canvas_w = w * 5
    canvas_h = h * 2

    # this is a translation matrix to move the images to the center of the canvas
    # shift by w * 2 to put the center image in the middle slot
    T = np.float32([
        [1, 0, w * 2],
        [0, 1, h // 4],
        [0, 0, 1]
    ])

    # combining the translation with each homography
    H13_final = np.dot(T, H13)
    H23_final = np.dot(T, H23)
    H43_final = np.dot(T, H43)
    H53_final = np.dot(T, H53)

    # warping the images together, the reference img just gets translated
    warped_img1 = cv2.warpPerspective(img1, H13_final, (canvas_w, canvas_h))
    warped_img2 = cv2.warpPerspective(img2, H23_final, (canvas_w, canvas_h))
    warped_img3 = cv2.warpPerspective(img3, T, (canvas_w, canvas_h))
    warped_img4 = cv2.warpPerspective(img4, H43_final, (canvas_w, canvas_h))
    warped_img5 = cv2.warpPerspective(img5, H53_final, (canvas_w, canvas_h))

    # compositing the images
    mosaic = np.maximum(warped_img1, warped_img2)
    mosaic = np.maximum(mosaic, warped_img3)
    mosaic = np.maximum(mosaic, warped_img4)
    mosaic = np.maximum(mosaic, warped_img5)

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