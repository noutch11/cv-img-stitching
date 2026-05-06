import numpy as np
import cv2
import sys

def computeH(im1_pts, im2_pts):
    n = im1_pts.shape[1]
    A = []
    for i in range(n):
        x, y = im1_pts[0, i], im1_pts[1, i] # the coordinates in img1
        xp, yp = im2_pts[0, i], im2_pts[1, i] # the corresponding coordinates in img2
        # each correspondence produces two linear equations, one for x-coord and one for y-coord
        # these are the two rows of matrix A
        A.append([-x, -y, -1, 0, 0, 0, x * xp, y * xp, xp])
        A.append([0, 0, 0, -x, -y, -1, x * yp, y * yp, yp])
    A = np.array(A)

    # solving Ah = 0 with SVD
    # the solution vector is the last row of Vt (last col of V)
    _, _, Vt = np.linalg.svd(A)
    sol_vector = Vt[-1]
    # reshape into the 3x3 homography matrix
    H = sol_vector.reshape(3, 3)
    return H / H[2, 2]  # normalizing the homography matrix

def ransac(corr, thresh, iter):
    N = corr.shape[0] # the total number of correspondences
    best_H = None # keeping track of the best homography after each iteration
    max_inliers = [] # the inliers for the best homography

    for i in range(iter):
        # choosing 4 random point pairs to test a potential homography
        idx = np.random.choice(N, 4, replace=False)
        pts1 = corr[idx, 0:2].T
        pts2 = corr[idx, 2:4].T
        H = computeH(pts1, pts2)

        # project all the points from img1 to img2 using H
        pts1_all = np.hstack([corr[:, 0:2], np.ones((N, 1))])
        proj = np.dot(H, pts1_all.T).T
        # normalizing the homogeneous coordinates
        proj = proj[:, :2] / proj[:, [2]]

        # calculating the Euclidean distances between the projected and actual points
        actual = corr[:, 2:4]
        dists = np.linalg.norm(actual - proj, axis=1)

        # the inliers are all points with a distance less than the threshold
        inliers = np.where(dists < thresh)[0]

        # update the best_H if this H has more inliers than the previous best_H does
        if len(inliers) > len(max_inliers):
            max_inliers = inliers
            best_H = H

    # re-estimate the homography using all inliers of the best_H
    pts1_in = corr[max_inliers, 0:2].T
    pts2_in = corr[max_inliers, 2:4].T
    H = computeH(pts1_in, pts2_in)

    return H, max_inliers

if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(1)
        
    img1_path, img2_path, output_path = sys.argv[1], sys.argv[2], sys.argv[3]
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    # detecting and matching features
    sift = cv2.SIFT_create()
    kp1, desc1 = sift.detectAndCompute(img1, None)
    kp2, desc2 = sift.detectAndCompute(img2, None)

    bf = cv2.BFMatcher()
    raw_matches = bf.knnMatch(desc1, desc2, k=2)

    # displaying raw matches
    img_raw = cv2.drawMatches(img1, kp1, img2, kp2, [m[0] for m in raw_matches], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.namedWindow("Raw Matches", cv2.WINDOW_NORMAL)
    cv2.imshow("Raw Matches", img_raw)
    cv2.waitKey(0)

    # thresholding the ratio to get the good matches
    good_matches = []
    for m, n in raw_matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    # displaying tentative correspondences
    img_tentative = cv2.drawMatches(img1, kp1, img2, kp2, good_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.namedWindow("Tentative Correspondences", cv2.WINDOW_NORMAL)
    cv2.imshow("Tentative Correspondences", img_tentative)
    
    # getting the best homography and its inliers
    corr = np.zeros((len(good_matches), 4))
    for i, m in enumerate(good_matches):
        (x1, y1) = kp1[m.queryIdx].pt
        (x2, y2) = kp2[m.trainIdx].pt
        corr[i] = [x1, y1, x2, y2]

    H, inliers_idx = ransac(corr, thresh=5.0, iter=2000) 

    # displaying the inlier correspondences only
    inlier_matches = [good_matches[i] for i in inliers_idx]
    img_inliers = cv2.drawMatches(img1, kp1, img2, kp2, inlier_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.namedWindow("Inlier Correspondences", cv2.WINDOW_NORMAL)
    cv2.imshow("Inlier Correspondences", img_inliers)
    
    np.save(output_path, H)
    cv2.waitKey(0)
    cv2.destroyAllWindows()