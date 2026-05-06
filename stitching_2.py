import numpy as np
import cv2
import sys

if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(1)

    img1 = cv2.imread(sys.argv[1])
    img2 = cv2.imread(sys.argv[2])
    H12 = np.load(sys.argv[3])
    
    # creating a canvas with 3 times the width of the original size in order to fit both images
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

    # warping the images together, the reference img just gets translated
    warped_img1 = cv2.warpPerspective(img1, H12_final, (canvas_w, canvas_h))
    warped_img2 = cv2.warpPerspective(img2, T, (canvas_w, canvas_h))

    # compositing the images
    mosaic = np.maximum(warped_img1, warped_img2)

    # resize for display so it can fit my screen screen
    scale = 0.6
    width = int(mosaic.shape[1] * scale)
    height = int(mosaic.shape[0] * scale)
    resized_mosaic = cv2.resize(mosaic, (width, height), interpolation=cv2.INTER_AREA)

    cv2.imshow("Img 1 and 2 Mosaic", resized_mosaic)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
