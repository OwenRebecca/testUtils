import os
import argparse
import imageio.v2 as imageio
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import pandas as pd

def calculate_metrics(original_img, generated_img):
    """
    Calculates PSNR and SSIM between two images.
    The images are converted to grayscale for SSIM calculation as a common practice.
    """
    # Ensure images are in the same format, uint8
    if original_img.dtype != np.uint8:
        original_img = (original_img * 255).astype(np.uint8)
    if generated_img.dtype != np.uint8:
        generated_img = (generated_img * 255).astype(np.uint8)

    # Resize generated image to match original if shapes are different
    if original_img.shape != generated_img.shape:
        print(f"  Warning: Shape mismatch. Resizing generated image from {generated_img.shape} to {original_img.shape}.")
        # Using PIL for resizing to handle different modes and data types smoothly
        from PIL import Image
        orig_pil = Image.fromarray(original_img)
        gen_pil = Image.fromarray(generated_img)
        gen_pil_resized = gen_pil.resize(orig_pil.size, Image.LANCZOS)
        generated_img = np.array(gen_pil_resized)

    # Calculate PSNR on the original (potentially color) images
    psnr_value = psnr(original_img, generated_img, data_range=255)

    # For SSIM, it's common to use grayscale images.
    # Convert to grayscale if they are color images
    def to_grayscale(img):
        if len(img.shape) == 3 and img.shape[2] == 3: # Color
            return np.dot(img[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
        elif len(img.shape) == 3 and img.shape[2] == 4: # Color with Alpha
            return np.dot(img[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
        return img # Already grayscale

    original_gray = to_grayscale(original_img)
    generated_gray = to_grayscale(generated_img)
    
    # Calculate SSIM on grayscale images
    ssim_value = ssim(original_gray, generated_gray, data_range=255)
    
    return psnr_value, ssim_value

def main():
    # parser = argparse.ArgumentParser(description="Compare image quality against original images.")
    # parser.add_argument("--original_dir", type=str, required=True, help="Directory containing the original images.")
    # parser.add_argument("--generated_dirs", type=str, nargs='+', required=True, help="List of directories containing generated images.")
    
    # args = parser.parse_args()

    # if not os.path.isdir(args.original_dir):
    #     print(f"Error: Original directory not found at '{args.original_dir}'")
    #     return

    results = []
    original_dir = r'D:\\CPlusPlusCode\\PA\\PAImages'
    generated_dirs = [r'D:\\pythonCode\\InterpolAI-main\\image\\int_1',
                      r'D:\\pythonCode\\InterpolAI-main\\image\\int_4_1',
                      r'D:\\pythonCode\\InterpolAI-main\\image\\int_9']
    
    original_images = sorted([f for f in os.listdir(original_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.bmp'))])

    if not original_images:
        print(f"No images found in the original directory: {original_dir}")
        return

    print(f"Found {len(original_images)} images in '{original_dir}'. Starting assessment...\n")

    for image_name in original_images:
        original_image_path = os.path.join(original_dir, image_name)
        try:
            original_image = imageio.imread(original_image_path)
        except Exception as e:
            print(f"Could not read original image {image_name}: {e}")
            continue

        for gen_dir in generated_dirs:
            if not os.path.isdir(gen_dir):
                print(f"  Skipping invalid directory: {gen_dir}")
                continue
            
            method_name = os.path.basename(gen_dir)
            generated_image_path = os.path.join(gen_dir, image_name)

            if not os.path.exists(generated_image_path):
                print(f"  Image '{image_name}' not found in '{gen_dir}'. Skipping.")
                continue

            try:
                generated_image = imageio.imread(generated_image_path)
                psnr_val, ssim_val = calculate_metrics(original_image, generated_image)
                
                results.append({
                    "Image": image_name,
                    "Method": method_name,
                    "PSNR": psnr_val,
                    "SSIM": ssim_val
                })
                print(f"  {image_name} vs {method_name}: PSNR={psnr_val:.2f}, SSIM={ssim_val:.4f}")

            except Exception as e:
                print(f"  Could not process {image_name} in {gen_dir}: {e}")

    if not results:
        print("\nNo comparisons were made. Please check your directories and file names.")
        return

    # Create a DataFrame and save to CSV
    df = pd.DataFrame(results)
    output_csv_path = "quality_assessment_results.csv"
    df.to_csv(output_csv_path, index=False)

    print(f"\nAssessment complete. Results saved to '{output_csv_path}'")

    # Print summary
    summary = df.groupby('Method')[['PSNR', 'SSIM']].mean().reset_index()
    print("\n--- Average Metrics per Method ---")
    print(summary.to_string(index=False))
    print("----------------------------------")


if __name__ == "__main__":
    main()