import numpy as np
import torch
import torch.nn.functional as F
import cv2
from utils import get_coord
from homography import get_homography, ransac


def warp(src_img, H, target_h, target_w):
    """
    [TO DO]
    1) Warp src_img (using homography matrix H) to the target plane
        with a window size=(target_h,target_w)

    Args:
        src_img: np.ndarray with shape (src_h,src_w,c)
        H: np.ndarray with shape (3,3)
        target_h: int
        target_w: int
    Returns:
        Warped src image
        np.ndarray with shape (target_h,target_w,c)

    Notice:
        RGB value of non-overlapping location between warped src_img
            and target plane should be repersented as [0,0,0](=black)
        hint) torch.nn.functional.grid_sample
    """

    ########### DO NOT MODIFY HERE ###########
    if not isinstance(src_img, np.ndarray):
        raise TypeError("src_img should be numpy array")
    ##########################################

    ##############
    src_h, src_w, c = src_img.shape

    yy, xx = torch.meshgrid(
        torch.arange(target_h, dtype=torch.float32),
        torch.arange(target_w, dtype=torch.float32),
        indexing='ij'
    )
    ones = torch.ones_like(xx)
    grid = torch.stack([xx, yy, ones], dim=-1).reshape(-1, 3).T

    H_inv = torch.tensor(np.linalg.inv(H), dtype=torch.float32)
    src_coords = H_inv @ grid
    src_coords[2, :] = torch.clamp(src_coords[2, :], min=1e-8)
    src_coords = src_coords / src_coords[2, :].clone()

    x_src = src_coords[0, :].reshape(target_h, target_w)
    y_src = src_coords[1, :].reshape(target_h, target_w)

    x_norm = 2.0 * x_src / (src_w - 1) - 1.0
    y_norm = 2.0 * y_src / (src_h - 1) - 1.0

    sampling_grid = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(0)

    src_tensor = torch.tensor(src_img.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0) / 255.0

    warped_tensor = F.grid_sample(
        src_tensor,
        sampling_grid,
        align_corners=True,
        padding_mode='zeros'
    )

    warped_tensor = torch.nan_to_num(warped_tensor, nan=0.0, posinf=0.0, neginf=0.0)

    warped_img = (warped_tensor.squeeze().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    ##############

    return warped_img


def get_transformed_corners(img, H):
    h, w = img.shape[:2]
    corners = np.array([
        [0, 0, 1],
        [w, 0, 1],
        [0, h, 1],
        [w, h, 1]
    ]).T
    transformed = H @ corners
    transformed /= transformed[2]
    return transformed[:2].T


def stitch(images):
    """
    [TO DO]
    1) Set the middle image as the reference(anchor) image
    2) Find homography matrix H for image pairs
        - If you implemented ransac() function, use it. Only use get_homography() if you didn't implement ransac().
    3) Warp and stitch images in the proper position
        - [HINT] If necessary, you can use get_transformed_corners() for dynamic canvas size calculation

    Args:
        images: list of np.ndarray with shape (h,w,c)

    Returns:
        stitched_img: np.ndarray with shape (stitched_h,stitched_w,c)

    Notice:
        get_coord() function should be used for getting coordinates of the image
        [IMPORTANT] This function should require 'get_coord()' only for 'len(images)-1' times
        get_homography() or ransac() function should be used for computing homography
        warp() function should be used for warping an image
    """
    
    ##############
    anchor_idx = len(images) // 2
    anchor_img = images[anchor_idx]
    h_anchor, w_anchor, _ = anchor_img.shape

    H_list = [None] * len(images)
    H_list[anchor_idx] = np.eye(3)

    for i in range(anchor_idx - 1, -1, -1):
        print(f"Computing homography from image {i} to image {i+1}")
        src_pts, dst_pts = get_coord(images[i], images[i + 1])
        H_i_to_i_plus_1 = ransac(src_pts, dst_pts)
        H_list[i] = H_list[i + 1] @ H_i_to_i_plus_1

    for i in range(anchor_idx + 1, len(images)):
        print(f"Computing homography from image {i} to image {i-1}")
        src_pts, dst_pts = get_coord(images[i], images[i - 1])
        H_i_to_i_minus_1 = ransac(src_pts, dst_pts)
        H_list[i] = H_list[i - 1] @ H_i_to_i_minus_1

    all_corners = []
    for i in range(len(images)):
        if H_list[i] is not None:
            corners = get_transformed_corners(images[i], H_list[i])
            all_corners.append(corners)

    if not all_corners:
        raise ValueError("No valid homographies computed")

    all_corners = np.vstack(all_corners)
    min_x, min_y = np.floor(all_corners.min(axis=0)).astype(int)
    max_x, max_y = np.ceil(all_corners.max(axis=0)).astype(int)

    target_w = max_x - min_x
    target_h = max_y - min_y

    offset = np.array([[1, 0, -min_x],
                       [0, 1, -min_y],
                       [0, 0, 1]], dtype=np.float64)

    stitched_img = np.zeros((target_h, target_w, 3), dtype=np.uint8)

    for i in range(len(images)):
        if H_list[i] is not None:
            H_warp = offset @ H_list[i]
            warped = warp(images[i], H_warp, target_h, target_w)

            gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
            mask = gray_warped > 0
            
            existing_mask = np.any(stitched_img > 0, axis=2)
            overlap_mask = mask & existing_mask
            
            if np.any(overlap_mask):
                stitched_img[overlap_mask] = (stitched_img[overlap_mask].astype(np.float32) + 
                                            warped[overlap_mask].astype(np.float32)) / 2
                stitched_img = stitched_img.astype(np.uint8)
            
            non_overlap_mask = mask & ~existing_mask
            stitched_img[non_overlap_mask] = warped[non_overlap_mask]
    ##############
    
    return stitched_img
