import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
from vqlayer import VQVAE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128

# 1. Prepare Data Loader (Same normalization as training)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Download/Load CIFAR-10
dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# 2. Initialize Model
# MUST match the hyperparameters used in training exactly
model = VQVAE(num_hiddens=128, num_residual_layers=2, num_embeddings=512, 
              embedding_dim=64, commitment_cost=0.25).to(device)

# IMPORTANT: In a real project, you would load weights here:
# model.load_state_dict(torch.load("vqvae_weights.pth"))
# For now, we assume 'model' in memory has the trained weights if you just ran main.py.
# If you closed the script, you are extracting garbage random noise.

model.eval() # Switch to Evaluation Mode (turns off Dropout/BatchNorm updates)


all_latents = []
all_labels = []

print("⏳ Starting Extraction Loop...")

# Turn off gradient calculation (saves massive amounts of memory)
with torch.no_grad():
    for i, (imgs, labels) in enumerate(loader):
        imgs = imgs.to(device)
        
        # A. Encode the Image
        # Pass through Encoder -> Conv layers -> 8x8 grid
        z = model.encoder(imgs)
        
        # B. Project Dimensions
        # 128 channels -> 64 channels
        z = model.pre_vq_conv(z)
        
        # C. Get the Clean Codes
        # We call the VQ layer directly.
        # It returns: loss, quantized, perplexity, indices
        # We only care about 'quantized' (the vectors) or indices.
        # Let's save the VECTORS for simpler Flow Matching math later.
        _, quantized, _ = model.vq_vae(z)
        
        # D. Move to CPU and Store
        # We cannot keep 50,000 tensors on GPU. Move to RAM.
        all_latents.append(quantized.cpu().numpy())
        all_labels.append(labels.numpy())
        
        if (i+1) % 50 == 0:
            print(f"Processed batch {i+1}/{len(loader)}")

# Combine all batches into one giant array
latents_array = np.concatenate(all_latents, axis=0)
labels_array = np.concatenate(all_labels, axis=0)

print(f"✅ Extraction Done.")
print(f"Latents Shape: {latents_array.shape}")
# Expected: (50000, 64, 8, 8) -> 50k images, 64 channels, 8x8 grid


np.save("cifar10_latents.npy", latents_array)
np.save("cifar10_labels.npy", labels_array)
print("💾 Data saved to disk.")