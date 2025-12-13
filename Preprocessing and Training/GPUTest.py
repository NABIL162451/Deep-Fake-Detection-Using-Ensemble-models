import torch

# Check if CUDA is available
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print(f"CUDA device name: {torch.cuda.get_device_name(0)}")
    print(f"Number of CUDA devices: {torch.cuda.device_count()}")
else:
    print("CUDA is not available.")

# Keep the script running to view the output
input("Press Enter to exit...")

