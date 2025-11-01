# Image comparison utility
# Copyright (c) 2025 Lllama
"""Image Compare - Generate similarity matrices for batches of images."""
import argparse
import os
import re
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

NUM_RE = re.compile("[0-9]+")

def numeric_key(name):
    """Sorting key function for sorting numbers in names by numeric value."""
    m = NUM_RE.search(name)
    if m is not None:
        return (int(m.group(0)), name)
    return (0, name)

def load_images_from_directory(directory_path, color_mode='RGB', max_count=0, rescale=None):
    """
    Load all images from a directory and return as numpy arrays.
    
    directory_path (str): Path to the directory containing images
    color_mode (str): 'RGB', 'HSV', 'LAB', or 'GRAY' for different color spaces
        
    Return a tuple of two lists:
        list: List of numpy arrays representing the images
        list: List of image filenames
    """
    images = []
    filenames = []
    
    # Supported image extensions
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # Get all image files in directory
    for filename in sorted(os.listdir(directory_path), key=numeric_key):
        file_ext = os.path.splitext(filename)[1].lower()
        if file_ext in valid_extensions:
            try:
                filepath = os.path.join(directory_path, filename)
                with Image.open(filepath) as img:
                    if rescale:
                        img.thumbnail(rescale)
                    if color_mode == 'RGB':
                        img_array = np.array(img.convert('RGB'))
                    elif color_mode == 'HSV':
                        img_array = np.array(img.convert('RGB'))
                        # Convert RGB to HSV
                        img_array = rgb_to_hsv(img_array)
                    elif color_mode == 'LAB':
                        img_array = np.array(img.convert('RGB'))
                        # Convert RGB to LAB
                        img_array = rgb_to_lab(img_array)
                    else:  # GRAY
                        img_array = np.array(img.convert('L'))

                    filename = NUM_RE.sub(lambda m: str(int(m.group(0))), filename)
                    
                    images.append(img_array)
                    filenames.append(filename)
                    print(f"Loaded: {filename} - Shape: {img_array.shape} - Mode: {color_mode}")
            except Exception as e:
                print(f"Error loading {filename}: {e}")
        if max_count > 0 and len(images) >= max_count:
            break
    
    return images, filenames

def rgb_to_hsv(rgb_array):
    """
    Convert RGB image array to HSV color space.
    
    rgb_array (numpy.ndarray): RGB image array
        
    Return:
    numpy.ndarray: HSV image array
    """
    rgb_normalized = rgb_array.astype(np.float32) / 255.0
    
    r, g, b = rgb_normalized[..., 0], rgb_normalized[..., 1], rgb_normalized[..., 2]
    
    max_val = np.max(rgb_normalized, axis=2)
    min_val = np.min(rgb_normalized, axis=2)
    delta = max_val - min_val
    
    # Hue calculation
    hue = np.zeros_like(max_val)
    
    # Red is max
    mask = (max_val == r) & (delta != 0)
    hue[mask] = (60 * ((g[mask] - b[mask]) / delta[mask]) + 360) % 360
    
    # Green is max
    mask = (max_val == g) & (delta != 0)
    hue[mask] = (60 * ((b[mask] - r[mask]) / delta[mask]) + 120) % 360
    
    # Blue is max
    mask = (max_val == b) & (delta != 0)
    hue[mask] = (60 * ((r[mask] - g[mask]) / delta[mask]) + 240) % 360
    
    # Saturation calculation
    saturation = np.zeros_like(max_val)
    mask = max_val != 0
    saturation[mask] = delta[mask] / max_val[mask]
    
    # Value is just the max
    value = max_val
    
    hsv_array = np.stack([hue / 360.0, saturation, value], axis=2)
    return (hsv_array * 255).astype(np.uint8)

def rgb_to_lab(rgb_array):
    """
    Convert RGB image array to LAB color space (approximate).
    This is a simplified version - for precise LAB conversion, consider using cv2 or skimage.
    
    rgb_array (numpy.ndarray): RGB image array
        
    Return:
    numpy.ndarray: LAB-like image array
    """
    # Simplified conversion: use luminance and color differences
    rgb_normalized = rgb_array.astype(np.float32) / 255.0
    
    # Calculate luminance (similar to L channel)
    luminance = 0.299 * rgb_normalized[..., 0] + 0.587 * rgb_normalized[..., 1] + 0.114 * rgb_normalized[..., 2]
    
    # Calculate color difference channels (approximate a and b)
    a_channel = rgb_normalized[..., 0] - rgb_normalized[..., 1]  # Red-Green difference
    b_channel = rgb_normalized[..., 2] - luminance  # Blue-Luminance difference
    
    # Normalize to 0-255 range
    luminance = (luminance * 255).astype(np.uint8)
    a_channel = (((a_channel + 1) / 2) * 255).astype(np.uint8)  # Normalize to positive range
    b_channel = (((b_channel + 1) / 2) * 255).astype(np.uint8)  # Normalize to positive range
    
    lab_array = np.stack([luminance, a_channel, b_channel], axis=2)
    return lab_array

def flatten_image(img_array, method='combined'):
    """
    Flatten image array into a 1D vector with different strategies for color handling.
    
    img_array (numpy.ndarray): Image array (grayscale or color)
    method (str): 'combined', 'separate', 'luminance', or 'histogram'
        
    Return:
        numpy.ndarray: Flattened 1D vector
    """
    if len(img_array.shape) == 2:  # Grayscale image
        return img_array.flatten()
    
    # Color image processing
    if method == 'combined':
        # Flatten all color channels into single vector
        return img_array.flatten()
    
    elif method == 'separate':
        # Flatten each channel separately and concatenate
        channels = [img_array[..., i].flatten() for i in range(img_array.shape[2])]
        return np.concatenate(channels)
    
    elif method == 'luminance':
        # Convert to luminance only (for RGB)
        if img_array.shape[2] == 3:
            luminance = 0.299 * img_array[..., 0] + 0.587 * img_array[..., 1] + 0.114 * img_array[..., 2]
            return luminance.flatten()
        else:
            return img_array.flatten()
    
    elif method == 'histogram':
        # Use color histograms as features
        hist_features = []
        for i in range(img_array.shape[2]):
            hist, _ = np.histogram(img_array[..., i], bins=64, range=(0, 255))
            hist_features.extend(hist)
        return np.array(hist_features)
    
    else:
        return img_array.flatten()

def compute_correlation_matrix(images, flatten_method='combined', correlation_type='pearson'):
    """
    Compute correlation matrix between all pairs of images with color consideration.
    
    images (list): List of image arrays
    flatten_method (str): Method for flattening color images
    correlation_type (str): 'pearson', 'spearman', or 'structural'
        
    Return:
        numpy.ndarray: Correlation matrix
    """
    n_images = len(images)
    correlation_matrix = np.zeros((n_images, n_images))
    
    # Flatten all images first
    flattened_images = [flatten_image(img, flatten_method) for img in images]
    
    # Compute correlation for each pair
    for i in range(n_images):
        print(f"Computing row {i+1}/{n_images}")
        for j in range(i, n_images):
            if i == j:
                correlation_matrix[i, j] = 1.0  # Perfect correlation with itself
            else:
                if correlation_type == 'pearson':
                    corr, _ = pearsonr(flattened_images[i], flattened_images[j])
                elif correlation_type == 'spearman':
                    from scipy.stats import spearmanr
                    corr, _ = spearmanr(flattened_images[i], flattened_images[j])
                elif correlation_type == 'structural':
                    # Structural similarity (requires same shape)
                    if images[i].shape == images[j].shape:
                        corr = structural_similarity(images[i], images[j])
                    else:
                        # Fall back to Pearson if shapes don't match
                        corr, _ = pearsonr(flattened_images[i], flattened_images[j])
                else:
                    corr, _ = pearsonr(flattened_images[i], flattened_images[j])
                
                correlation_matrix[i, j] = corr
                correlation_matrix[j, i] = corr  # Symmetric matrix
    
    return correlation_matrix

def structural_similarity(img1, img2):
    """
    Calculate simplified structural similarity between two images.
    This is a simplified version - for full SSIM, use skimage.metrics.structural_similarity.
    
    img1, img2 (numpy.ndarray): Input images
        
    Return:
        float: Structural similarity measure
    """
    # Simple implementation - you can replace this with skimage's SSIM for better results
    if len(img1.shape) == 3:
        # Convert to grayscale for simplicity
        if img1.shape[2] == 3:
            lum1 = 0.299 * img1[..., 0] + 0.587 * img1[..., 1] + 0.114 * img1[..., 2]
            lum2 = 0.299 * img2[..., 0] + 0.587 * img2[..., 1] + 0.114 * img2[..., 2]
        else:
            lum1 = img1.mean(axis=2)
            lum2 = img2.mean(axis=2)
    else:
        lum1, lum2 = img1, img2
    
    # Simple similarity based on normalized cross-correlation
    lum1_flat = lum1.flatten().astype(np.float64)
    lum2_flat = lum2.flatten().astype(np.float64)
    
    lum1_flat = (lum1_flat - lum1_flat.mean()) / (lum1_flat.std() + 1e-8)
    lum2_flat = (lum2_flat - lum2_flat.mean()) / (lum2_flat.std() + 1e-8)
    
    similarity = np.correlate(lum1_flat, lum2_flat)[0] / len(lum1_flat)
    return max(0, similarity)  # Ensure non-negative

def create_correlation_visualization(correlation_matrix, filenames, output_path, title_suffix=""):
    """
    Create and save a visualization of the correlation matrix.
    
    correlation_matrix (numpy.ndarray): Correlation matrix
    filenames (list): List of image filenames for labels
    output_path (str): Path to save the output image
    title_suffix (str): Additional text for the title
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create the heatmap
    im = ax.imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Correlation Coefficient', rotation=270, labelpad=20)
    
    # Set labels
    MAX_LABELS = 64
    label_names = list(filenames)
    if len(label_names) > MAX_LABELS:
        interval = (len(label_names) + MAX_LABELS - 1) // MAX_LABELS
        for i in range(len(label_names)):
            if i % interval != 0:
                label_names[i] = ""
    ax.set_xticks(np.arange(len(label_names)))
    ax.set_yticks(np.arange(len(label_names)))
    ax.set_xticklabels(label_names, rotation=45, ha='right')
    ax.set_yticklabels(label_names)
    
    num = len(filenames)

    # Add correlation values as text for small matrices
    if num <= 10:
        for i in range(len(filenames)):
            for j in range(len(filenames)):
                text = ax.text(j, i, f'{correlation_matrix[i, j]:.2f}',
                              ha="center", va="center", color="black", fontsize=8)
 
    # Increase the image dimension for large matrices
    if num > 10:
        dpi = min(300 + (num - 10), 1200)
    else:
        dpi = 300
    title = "Image Correlation Matrix"
    if title_suffix:
        title += f" - {title_suffix}"
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.show()

def save_raw_correlation_image(correlation_matrix, output_path):
    """
    Save the correlation matrix as a raw image where pixel intensity
    represents correlation strength.
    
    correlation_matrix (numpy.ndarray): Correlation matrix
    output_path (str): Path to save the raw correlation image
    """
    # Normalize correlation values from [-1, 1] to [0, 255] for image display
    normalized_matrix = ((correlation_matrix + 1) / 2 * 255).astype(np.uint8)
    
    # Create image from normalized matrix
    correlation_image = Image.fromarray(normalized_matrix, mode='L')
    correlation_image.save(output_path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", '-i', default='.', help="Input directory")
    parser.add_argument("--output-dir", '-o', default='.', help="Output directory")
    parser.add_argument("--color-mode", choices=['RGB', 'HSV', 'LAB', 'GRAY'], default='RGB', help="Color mode")
    parser.add_argument("--flatten-method", choices=['combined', 'separate', 'luminance', 'histogram'], default='combined', help="How color channels are flattened")
    parser.add_argument("--correlation-type", choices=['pearson', 'spearman', 'structural'], default='pearson', help="Method for computing correlation")
    parser.add_argument("--max-count", default=0, type=int, help="Maximum number of images to process")
    parser.add_argument("--rescale", default="", type=str, help="Rescale to this resolution ({width}x{height})")
    args = parser.parse_args()

    # Configuration
    input_directory = args.input_dir
    
    # Color processing options
    color_mode = args.color_mode
    flatten_method = args.flatten_method
    correlation_type = 'pearson'  # Options: 'pearson', 'spearman', 'structural'

    # Check if directory exists
    if not os.path.exists(input_directory):
        print(f"Error: Directory '{input_directory}' does not exist.")
        return
    
    rescale = None
    if args.rescale:
        if 'x' in args.rescale:
            width, height = args.rescale.split('x')
            rescale = (int(width), int(height))
        else:
            rescale = (int(args.rescale), int(args.rescale))

    # Load images with color processing
    print("Loading images with color processing...")
    images, filenames = load_images_from_directory(input_directory, color_mode, args.max_count, rescale)
    
    if len(images) == 0:
        print("No images found in the directory.")
        return
    
    print(f"\nSuccessfully loaded {len(images)} images.")
    print(f"Color mode: {color_mode}")
    print(f"Flatten method: {flatten_method}")
    print(f"Correlation type: {correlation_type}")
    
    # Compute correlation matrix
    print("Computing correlation matrix...")
    correlation_matrix = compute_correlation_matrix(images, flatten_method, correlation_type)
    
    # Print correlation matrix
    print("\nCorrelation Matrix:")
    print(correlation_matrix)
    
    # Create output filename with configuration info
    config_suffix = f"{color_mode}_{flatten_method}_{correlation_type}"
    if args.max_count:
        config_suffix=f"{config_suffix}_{args.max_count}"
    if args.rescale:
        config_suffix=f"{config_suffix}_r{args.rescale}"
    output_correlation_viz = os.path.join(args.output_dir, f"correlation_matrix_{config_suffix}.png")
    output_raw_image = os.path.join(args.output_dir, f"correlation_image_{config_suffix}.png")
    output_raw_data = os.path.join(args.output_dir, f"correlation_data_{config_suffix}.csv")

    with open(output_raw_data, "w") as fd:
        for row in correlation_matrix:
            row = ",".join(f"{val:.4f}" for val in row)
            print(row, file=fd)

    # Create and save visualization
    print("\nCreating correlation visualization...")
    title_suffix = f"{color_mode}, {flatten_method}, {correlation_type}"
    create_correlation_visualization(correlation_matrix, filenames, output_correlation_viz, title_suffix)
    
    # Save raw correlation image
    print("Saving raw correlation image...")
    save_raw_correlation_image(correlation_matrix, output_raw_image)
    
    # Print some statistics
    print(f"\nCorrelation Statistics:")
    print(f"Mean correlation: {np.mean(correlation_matrix):.3f}")
    print(f"Std deviation: {np.std(correlation_matrix):.3f}")
    print(f"Min correlation: {np.min(correlation_matrix):.3f}")
    print(f"Max correlation: {np.max(correlation_matrix):.3f}")

if __name__ == "__main__":
    main()
