# Computer Vision: Image Stitching

A robust image processing pipeline that implements **Homography Estimation** and **RANSAC** from scratch to generate seamless 3-image and 5-image panoramas.

## Key Engineering Features (Written by me)
* **Direct Linear Transform (DLT) Engine:** Independently authored the `computeH` function to solve the homography matrix using **Singular Value Decomposition (SVD)** on the $Ah=0$ system, mapping coordinates between divergent perspectives.
* **RANSAC Outlier Rejection:** Engineered a custom RANSAC pipeline to iteratively identify the best homography matrix by maximizing inlier counts, ensuring stable alignment despite noisy feature matches.
* **Multi-Image Panorama Stitching:** Developed specialized logic to handle both 3-image and 5-image datasets, utilizing strategic translation matrices to anchor a reference image and expand the coordinate canvas.
* **Automated Post-Process Cropping:** Authored an intelligent `crop_black_regions` algorithm that iteratively evaluates a binary mask and shrinks the bounding box to remove invalid black pixels resulting from perspective warping.

## Technical Engineering Highlights
* **Geometric Warping:** Demonstrated expertise in projective geometry by chaining homographies and utilizing `cv2.warpPerspective` for precise spatial alignment.
* **Canvas Management:** Engineered a dynamic canvas system that calculates required dimensions based on image offsets, preventing clipping during the compositing phase.
* **Optimized Numerical Math:** Leveraged NumPy for vectorized matrix operations, critical for performing the hundreds of iterations required by the RANSAC algorithm.
* **Compositing Logic:** Utilized `np.maximum` intensity blending to merge overlapping warped images into a single, cohesive mosaic.

## Project Structure
* **`homography.py`**: Core algorithmic implementation of SVD-based homography and RANSAC outlier rejection.
* **`stitching_2.py / _3.py / _5.py`**: Application scripts managing the warping, translation, and recursive cropping logic for different panorama scales.
* A curated dataset of instructor-provided images used to benchmark the algorithm's performance across varied scenes.

***

**Note:** This project was developed as part of the **Computer Vision** curriculum at UMBC. The core logic for homography estimation, RANSAC, and panorama compositing was written by me, but the project template was provided as part of the coursework structure.
