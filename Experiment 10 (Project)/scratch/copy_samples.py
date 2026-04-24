import os
import shutil
import random

def copy_disease_samples(source_dir, target_dir, samples_per_disease=2):
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        print(f"Created directory: {target_dir}")

    diseases = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
    
    for disease in diseases:
        disease_path = os.path.join(source_dir, disease)
        images = [f for f in os.listdir(disease_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not images:
            print(f"No images found for {disease}")
            continue
        
        # Select 1 or 2 images
        num_to_copy = min(len(images), samples_per_disease)
        selected_images = random.sample(images, num_to_copy)
        
        for img in selected_images:
            src_file = os.path.join(disease_path, img)
            # Prefix the filename with the disease name to avoid collisions
            dest_file = os.path.join(target_dir, f"{disease}_{img}")
            shutil.copy2(src_file, dest_file)
            print(f"Copied {img} for {disease}")

if __name__ == "__main__":
    source = r"e:\0000001\new4 - check\dataset\train"
    target = r"e:\0000001\new4 - check\disease_samples"
    copy_disease_samples(source, target)
    print("\nSuccessfully created disease_samples folder.")
