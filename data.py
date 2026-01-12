import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_set = torchvision.datasets.CIFAR10(root='./data', train=True,
                                        download=True, transform=transform)

if __name__ == '__main__':
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=64,
                                              shuffle=True, num_workers=2)

    data_iter = iter(train_loader)
    images, labels = next(data_iter)

    print(f"Batch Shape: {images.shape}") 
    # Should be: [64, 3, 32, 32] -> (64 images, 3 color channels, 32 height, 32 width)

    # We need to un-normalize to show it properly (Map -1..1 back to 0..1)
    def imshow(img):
        img = img / 2 + 0.5     
        npimg = img.numpy()
        plt.imshow(np.transpose(npimg, (1, 2, 0)))
        plt.show()

    imshow(torchvision.utils.make_grid(images[:4]))
    print("Classes:", labels[:4])