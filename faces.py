import argparse
import os
import cv2
import numpy as np
from PIL import Image

# =================================== IMPLEMENT YOUR CODE HERE ===================================



# =================================== IMPLEMENT YOUR CODE HERE ===================================


# ==================================== SHOULD NOT BE MODIFIED ====================================
def save_output_file(output_file, variance_ratio, num_components, average_error, errors, recognized_indices):
    with open(output_file, 'w') as f:
        f.write("########## STEP 1 ##########\n")
        f.write(f"Input Percentage: {variance_ratio}\n")
        dim_str = str(num_components) if num_components is not None else "None"
        f.write(f"Selected Dimension: {dim_str}\n\n")
        
        f.write("########## STEP 2 ##########\n")
        f.write("Reconstruction error\n")
        avg_str = f"{average_error:.4f}" if average_error is not None else "None"
        f.write(f"average: {avg_str}\n")
        
        if errors is None:
            errors = [None] * 40
        for i, error in enumerate(errors, start=1):
            if error is None:
                err_str = "None"
            else:
                err_str = f"{error:.4f}"
            f.write(f"{i:02}: {err_str}\n")
        f.write("\n")
        
        f.write("########## STEP 3 ##########\n")
        if recognized_indices is None:
            recognized_indices = [None] * 5
        for i, index in enumerate(recognized_indices, start=1):
            if index is None:
                idx_str = "None"
            else:
                idx_str = f"face{index+1:02}.pgm"
            f.write(f"test{i:02}.pgm => {idx_str}\n")
# ==================================== SHOULD NOT BE MODIFIED ====================================


def main():
    # ==================================== SHOULD NOT BE MODIFIED ====================================
    parser = argparse.ArgumentParser(description="PCA-based face recognition (Task 1)")

    parser.add_argument("--train_folder", "-tr", required=True,
                        help="Path to training images folder")
    parser.add_argument("--test_folder", "-te", required=True,
                        help="Path to test images folder")
    parser.add_argument("--output_file", "-o", default="output.txt",
                        help="File to save textual results")
    parser.add_argument("--variance_percentage", "-v", type=float,
                        default=0.95, help="Variance ratio for PCA")
    
    args = parser.parse_args()
    # ==================================== SHOULD NOT BE MODIFIED ====================================

    # ========================================= INSTRUCTIONS =========================================
    ### STEP 1: Principal Components Selection ###
    # TODO
    # 1) compute principal components using SVD on training images
    # 2) select the number of components based on the variance ratio
    # NOTE
    # use `num_components` to store the number of selected components (int)
    # ========================================= INSTRUCTIONS =========================================

    # =================================== IMPLEMENT YOUR CODE HERE ===================================
    training_vectors = []
    file_list = sorted([f for f in os.listdir(args.train_folder) if f.endswith('.pgm')])
    
    for filename in file_list:
        full_path = os.path.join(args.train_folder, filename)
        image = Image.open(full_path).convert('L')
        image_vector = np.asarray(image, dtype=np.float32).flatten()
        training_vectors.append(image_vector)

    X = np.stack(training_vectors, axis=0)
    mean_face = np.mean(X, axis=0)
    centered_X = X - mean_face

    U, S, Vt = np.linalg.svd(centered_X, full_matrices=False)

    eigenvalues = S ** 2
    variance_accumulated = np.cumsum(eigenvalues)
    total_variance = np.sum(eigenvalues)
    variance_threshold = args.variance_percentage

    num_components = np.searchsorted(variance_accumulated / total_variance, variance_threshold) + 1




    # =================================== IMPLEMENT YOUR CODE HERE ===================================

    # ========================================= INSTRUCTIONS =========================================
    ### STEP 2: Image Reconstruction ###
    # TODO
    # 1) reconstruct training images using the selected principal component
    # 2) save the reconstructed images in the `results` folder (use the same name as the original images)
    # 3) compute the reconstruction error for each image and save it
    # NOTE
    # use `errors` to store the reconstruction errors (list of floats)
    # use `average_error` to store the average error (float)
    # ========================================= INSTRUCTIONS =========================================

    # =================================== IMPLEMENT YOUR CODE HERE ===================================
    os.makedirs("results", exist_ok=True)

    V_pca = Vt[:num_components]
    Z = centered_X @ V_pca.T
    X_reconstructed = Z @ V_pca + mean_face

    errors = []
    ref_shape = Image.open(os.path.join(args.train_folder, file_list[0])).size
    W, H = ref_shape

    for fname in os.listdir(args.test_folder):
        if fname.endswith('.pgm'):
            assert Image.open(os.path.join(args.test_folder, fname)).size == (W, H)

    for idx, reconstructed in enumerate(X_reconstructed):
        original = X[idx]
        mse = np.mean((original - reconstructed) ** 2)
        errors.append(mse)

        reshaped = reconstructed.reshape((H, W))
        clipped = np.clip(reshaped, 0, 255).astype(np.uint8)
        img = Image.fromarray(clipped)
        img.save(os.path.join("results", file_list[idx]))

    average_error = np.mean(errors)

    # ========================================= INSTRUCTIONS =========================================
    ### STEP 3: Face Recognition ###
    # TODO
    # 1) recognize the test images using the nearest neighbor algorithm
    # 2) find the closest identity of each test image among the identities in the reconstructed training images
    # NOTE
    # use `recognized_indices` to store the indices of the recognized faces (list of ints)
    # ========================================= INSTRUCTIONS =========================================

    # =================================== IMPLEMENT YOUR CODE HERE ===================================
    
# Load and preprocess test images
    test_files = sorted([f for f in os.listdir(args.test_folder) if f.endswith('.pgm')])
    test_vectors = []

    for name in test_files:
        path = os.path.join(args.test_folder, name)
        img = Image.open(path).convert('L')
        arr = np.asarray(img, dtype=np.float32).flatten()
        test_vectors.append(arr)

    test_X = np.stack(test_vectors, axis=0)
    recognized_indices = []

    for query in test_X:
        centered_query = query - mean_face
        projected = centered_query @ V_pca.T
        recovered = projected @ V_pca + mean_face

        dists = np.linalg.norm(X_reconstructed - recovered.reshape(1, -1), axis=1)
        closest = np.argmin(dists)  # just the best match
        recognized_indices.append(closest)


    # =================================== IMPLEMENT YOUR CODE HERE ===================================

    # ==================================== SHOULD NOT BE MODIFIED ====================================
    # Save output text file
    save_output_file(args.output_file, args.variance_percentage,
                     num_components, average_error, errors, recognized_indices)
    # ==================================== SHOULD NOT BE MODIFIED ====================================

if __name__ == "__main__":
    main()
