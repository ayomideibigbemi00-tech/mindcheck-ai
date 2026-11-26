
import torch
import transformers

print("PYTORCH VERSION:", torch.__version__)
print("TRANSFORMERS VERSION:", transformers.__version__)

if torch.cuda.is_available():
    print("GPU AVAILABLE:", torch.cuda.get_device_name(0))
else:
    print("GPU AVAILABLE: No")
    print("Training will use the CPU unless another accelerator is configured.")
