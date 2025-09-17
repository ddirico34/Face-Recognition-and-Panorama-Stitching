import numpy as np
import random
import time
from utils import reprojection_error, opencv_error


def get_homography(src_points, dst_points):
    """
    [TO DO]
    1) Solve for the homography given arbitrary number of point correspondences

    Args:
        src_points: np.ndarray with shape (num_points,2), 2=> xy(or wh) axis
        dst_points: np.ndarray with shape (num_points,2), 2=> xy(or wh) axis
        (i)th correspondence: src_points[i] <-> dst_points[i]
    Returns:
        Homography matrix H: H(src)->dst
        np.ndarray with shape (3,3)
        
    Notice:
        H[2,2] should be scaled to 1.0
    """
    ##############
    num_points = src_points.shape[0]
    A = []

    for i in range(num_points):
        x, y = src_points[i]
        x_prime, y_prime = dst_points[i]

        A.append([-x, -y, -1, 0, 0, 0, x * x_prime, y * x_prime, x_prime])
        A.append([0, 0, 0, -x, -y, -1, x * y_prime, y * y_prime, y_prime])

    A = np.array(A)
    _, _, Vt = np.linalg.svd(A)
    h = Vt[-1]
    H = h.reshape((3, 3))
    H /= H[2, 2]
    ##############

    return H


def ransac(src_points, dst_points):
    """
    [TO DO]
    1) Run the RANSAC algorithm and find the best homography
    2) Use get_homography() to solve for the homography

    Args:
        src_points: np.ndarray with shape (num_points,2), 2=> xy(or wh) axis
        dst_points: np.ndarray with shape (num_points,2), 2=> xy(or wh) axis
        (i)th correspondence: src_points[i] <-> dst_points[i]
    Returns:
        Homography matrix H: H(src)->dst
        np.ndarray with shape (3,3)

    Notice:
        H[2,2] should be scaled to 1.0
        get_homography() can be used
        Runtime of this function should be less than 10.0 seconds with 10 correspondences
    """
    
    ############## DO NOT MODIFY HERE ##############
    num_iterations = 20000
    threshold = 3.0
    start_time = time.time()
    print("RANSAC started")
    ################################################

    ##############
    best_H = None
    max_inliers = 0
    best_inlier_mask = None
    best_total_error = float('inf')

    num_points = src_points.shape[0]

    for iteration in range(num_iterations):
        indices = random.sample(range(num_points), 4)
        src_sample = src_points[indices]
        dst_sample = dst_points[indices]

        try:
            v1 = src_sample[1] - src_sample[0]
            v2 = src_sample[2] - src_sample[0]
            area = abs(np.cross(v1, v2))
            if area < 50:
                continue
                
            H_candidate = get_homography(src_sample, dst_sample)
            
            if H_candidate is None or np.any(np.isnan(H_candidate)) or np.any(np.isinf(H_candidate)):
                continue
                
            src_homog = np.hstack([src_points, np.ones((num_points, 1))])
            projected = (H_candidate @ src_homog.T).T
            
            if np.any(np.abs(projected[:, 2]) < 1e-8):
                continue
                
            projected /= projected[:, [2]]
            
            if np.any(np.abs(projected[:, :2]) > 1e5):
                continue

            error = np.linalg.norm(projected[:, :2] - dst_points, axis=1)
            inliers = error < threshold
            num_inliers = np.sum(inliers)
            
            if num_inliers < 4:
                continue
                
            total_error = np.mean(error)

            is_better = False
            if num_inliers > max_inliers:
                is_better = True
            elif num_inliers == max_inliers and total_error < best_total_error:
                is_better = True

            if is_better:
                max_inliers = num_inliers
                best_total_error = total_error
                best_H = H_candidate.copy()
                best_inlier_mask = inliers.copy()
                
        except:
            continue

    H = best_H
    if (best_inlier_mask is not None and 
        max_inliers >= 4 and 
        best_total_error < threshold * 3):
        
        try:
            inlier_src = src_points[best_inlier_mask]
            inlier_dst = dst_points[best_inlier_mask]
            H_refined = get_homography(inlier_src, inlier_dst)
            
            if H_refined is not None and not np.any(np.isnan(H_refined)) and not np.any(np.isinf(H_refined)):
                src_homog = np.hstack([src_points, np.ones((num_points, 1))])
                projected_refined = (H_refined @ src_homog.T).T
                
                if not np.any(np.abs(projected_refined[:, 2]) < 1e-8):
                    projected_refined /= projected_refined[:, [2]]
                    
                    if not np.any(np.abs(projected_refined[:, :2]) > 1e5):
                        error_refined = np.mean(np.linalg.norm(projected_refined[:, :2] - dst_points, axis=1))
                        
                        if error_refined < best_total_error:
                            H = H_refined
        except:
            pass
    ##############

    ############## DO NOT MODIFY HERE ##############
    end_time = time.time()
    print(f"RANSAC runtime: {end_time - start_time:.2f} seconds")
    if H is not None:
        print(f"Reprojection error for RANSAC homography: {reprojection_error(H, src_points, dst_points):.2f}")
        print(f"OpenCV reprojection error: {opencv_error(src_points, dst_points):.2f}")
    ################################################

    return H
