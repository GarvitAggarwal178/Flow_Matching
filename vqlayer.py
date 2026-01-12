import torch
import torch.nn as nn
import torch.nn.functional as F
from model import Encoder, Decoder

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super(VectorQuantizer, self).__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        
        self.embedding = nn.Embedding(self.num_embeddings, self.embedding_dim)
        self.embedding.weight.data.uniform_(-1/self.num_embeddings, 1/self.num_embeddings)

    def forward(self, inputs):
        # inputs shape: [Batch, Channel, Height, Width] -> [64, 64, 8, 8]
        # We need to flatten it to treat every pixel as a separate vector to quantize.
        
        # 1. Reshape to [Batch, Height, Width, Channel]
        inputs = inputs.permute(0, 2, 3, 1).contiguous()
        input_shape = inputs.shape
        
        # 2. Flatten to [N, Channel] -> [64*8*8, 64] -> [4096, 64]
        flat_input = inputs.view(-1, self.embedding_dim)
        
        distances = (torch.sum(flat_input**2, dim=1, keepdim=True) 
                    + torch.sum(self.embedding.weight**2, dim=1)
                    - 2 * torch.matmul(flat_input, self.embedding.weight.t()))
            
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        

        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)
        
        quantized = torch.matmul(encodings, self.embedding.weight).view(input_shape)
        

        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        
        loss = q_latent_loss + self.commitment_cost * e_latent_loss
        
        quantized = inputs + (quantized - inputs).detach()
        
        quantized = quantized.permute(0, 3, 1, 2).contiguous()
        
        return loss, quantized, encoding_indices

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Setup: Dictionary of 10 words, each of size 16
    vq = VectorQuantizer(num_embeddings=10, embedding_dim=16).to(device)
    
    # Dummy Data: Batch 2, 16 channels, 4x4 image
    dummy_input = torch.randn(2, 16, 4, 4).to(device)
    
    # Run
    loss, out, _ = vq(dummy_input)
    
    print(f"Input Shape:  {dummy_input.shape}")
    print(f"Output Shape: {out.shape}")
    print(f"Loss Value:   {loss.item()}")
    
    # The crucial check:
    if dummy_input.shape == out.shape:
        print("✅ Shapes match. Gradient bridge established.")
    else:
        print("❌ CRITICAL FAILURE: Shapes do not match.")

class VQVAE(nn.Module):
    def __init__(self, num_hiddens, num_residual_layers, num_embeddings, embedding_dim, commitment_cost):
        super().__init__()
        
        # 1. The Compressor
        self.encoder = Encoder(3, num_hiddens, num_residual_layers)
        
        # 2. The Projector (128 -> 64)
        self.pre_vq_conv = nn.Conv2d(num_hiddens, embedding_dim, kernel_size=1, stride=1)
        
        # 3. The Bottleneck (Discrete)
        self.vq_vae = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        
        # 4. The Reconstructor
        self.decoder = Decoder(embedding_dim, num_hiddens, num_residual_layers)

    def forward(self, x):
        # A. Encode (Image -> Continuous Latent)
        z = self.encoder(x)
        
        # B. Project (Match Codebook dimension)
        z = self.pre_vq_conv(z)
        
        # C. Quantize (Continuous -> Discrete)
        # Returns: loss (to optimize), quantized (for decoder), perplexity (debug)
        loss, quantized, perplexity = self.vq_vae(z)
        
        # D. Decode (Discrete Latent -> Image)
        x_recon = self.decoder(quantized)
        
        return loss, x_recon, perplexity