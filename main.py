import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import torch.nn.functional as F

from vqlayer import VQVAE


BATCH_SIZE = 64
NUM_EPOCHS = 20        
LEARNING_RATE = 1e-3   
NUM_HIDDENS = 128      # Encoder/Decoder widt
NUM_RESIDUAL_LAYERS = 2
NUM_EMBEDDINGS = 512   # Size of Codebook
EMBEDDING_DIM = 64     # Size of each code
COMMITMENT_COST = 0.25 # How much to force Encoder to commit

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Normalize to [-1, 1] because our data is centered
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                            download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

model = VQVAE(NUM_HIDDENS, NUM_RESIDUAL_LAYERS, NUM_EMBEDDINGS, 
              EMBEDDING_DIM, COMMITMENT_COST).to(device)

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, amsgrad=False)


model.train()

for epoch in range(NUM_EPOCHS):
    train_loss = []
    train_recon_error = []
    train_perplexity = []
    
    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.to(device) # Shape: [64, 3, 32, 32]
        
        # A. Forward Pass
        # vq_loss is the sum of Codebook Loss + Commitment Loss
        vq_loss, data_recon, perplexity = model(data)
        
        # B. Reconstruction Loss (MSE)
        # We compare the output image directly to the input image
        recon_loss = F.mse_loss(data_recon, data)
        
        # C. Total Loss
        loss = recon_loss + vq_loss
        
        # D. Backward Pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        

        train_loss.append(loss.item())
        train_recon_error.append(recon_loss.item())
        train_perplexity.append(torch.mean(perplexity.float()).item())
        
        if (batch_idx + 1) % 100 == 0:
            print(f'Epoch {epoch+1} [{batch_idx+1}/{len(train_loader)}] '
                  f'Loss: {np.mean(train_loss):.4f} '
                  f'Recon: {np.mean(train_recon_error):.4f} '
                  f'Perplexity: {np.mean(train_perplexity):.4f}')
