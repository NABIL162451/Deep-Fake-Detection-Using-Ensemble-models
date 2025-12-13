import os
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# Preprocessing transformations (resize and minimal normalization)
preprocessing = transforms.Compose([
    transforms.Resize((256, 256)),                         # Resize to 256x256
    transforms.ToTensor(),                                 # Convert to Tensor
])

# Augmentation transformations (should be applied to PIL images)
augmentations = transforms.Compose([
    transforms.RandomRotation(degrees=10),                 # Small rotation
    transforms.RandomHorizontalFlip(p=0.5),                # Horizontal flip
    transforms.RandomResizedCrop(size=(224, 224), scale=(0.9, 1.0)),  # Random slight crop
])

# Function to preprocess and augment images with progress and status messages
def process_and_augment_images(input_dir, output_dir, augment_factor=3):
    """
    Process and augment images from the input directory and save them in the output directory.
    
    Parameters:
    input_dir (str): The directory containing the original images.
    output_dir (str): The directory to save the augmented images.
    augment_factor (int): The factor by which to increase the dataset size. For 140k -> 420k, use 3.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    class_dirs = os.listdir(input_dir)
    
    for class_name in class_dirs:
        class_path = os.path.join(input_dir, class_name)
        output_class_path = os.path.join(output_dir, class_name)

        if not os.path.exists(output_class_path):
            os.makedirs(output_class_path)

        images = os.listdir(class_path)
        total_images = len(images)

        # Log starting message
        print(f"Processing {class_name} in {input_dir} folder: {total_images} images found...")

        processed_count = 0

        for img_name in tqdm(images, desc=f"Processing {class_name}"):
            img_path = os.path.join(class_path, img_name)
            try:
                img = Image.open(img_path).convert('RGB')  # Open the image as PIL

                # Preprocess the image (resize and normalize)
                preprocessed_img = preprocessing(img)  # This converts to tensor for normalization

                # Apply original image and augmented versions
                for i in range(augment_factor):  # Original + augmented versions
                    if i == 0:
                        augmented_img_pil = img  # The original preprocessed image
                    else:
                        augmented_img_pil = augmentations(img)  # Apply augmentations to PIL image

                    # Save the augmented image
                    save_path = os.path.join(output_class_path, f"{img_name.split('.')[0]}_aug_{i}.jpg")
                    augmented_img_pil.save(save_path)
                
                processed_count += 1

            except Exception as e:
                print(f"Error processing {img_name}: {str(e)}")

        # Log completion message for each class
        print(f"Finished processing {processed_count}/{total_images} images from {class_name} folder.")

# Paths to the dataset
train_dir = '/media/intisar/dataset/CSE498rHSM/nabil/140k/train'
val_dir = '/media/intisar/dataset/CSE498rHSM/nabil/140k/validation'
test_dir = '/media/intisar/dataset/CSE498rHSM/nabil/140k/test'

# Output directories for the augmented dataset
new_train_dir = '/media/intisar/dataset/CSE498rHSM/nabil/420k/train'
new_val_dir = '/media/intisar/dataset/CSE498rHSM/nabil/420k/validation'
new_test_dir = '/media/intisar/dataset/CSE498rHSM/nabil/420k/test'

# Process and augment images for each dataset with detailed logging
print("Starting augmentation for training images...")
process_and_augment_images(train_dir, new_train_dir)
print("Training images augmentation complete.")

print("Starting augmentation for validation images...")
process_and_augment_images(val_dir, new_val_dir)
print("Validation images augmentation complete.")

print("Starting augmentation for test images...")
process_and_augment_images(test_dir, new_test_dir)
print("Test images augmentation complete.")

