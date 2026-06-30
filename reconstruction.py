import os
import argparse
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class Encoder(nn.Module):
    def __init__(self, latent_dim):
        super(Encoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, latent_dim)
        )
    def forward(self, x): return self.encoder(x)

class Decoder(nn.Module):
    def __init__(self, latent_dim):
        super(Decoder, self).__init__()
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 3136),
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )
    def forward(self, x): return self.decoder(x)

class Autoencoder(nn.Module):
    def __init__(self, latent_dim):
        super(Autoencoder, self).__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)
    def forward(self, x):
        return self.decoder(self.encoder(x))

# 2. Pengaturan Argumen Terminal
parser = argparse.ArgumentParser(description="Merekonsruksi Citra Fashion-MNIST via Terminal")
parser.add_argument("--model", type=str, required=True, help="Path ke file model .pth")
parser.add_argument("--index", type=int, required=True, help="Indeks data gambar yang ingin direkonstruksi")
parser.add_argument("--latent_dim", type=int, required=True, help="Ukuran latent dimension model (2, 8, atau 32)")
parser.add_argument("--csv_test", type=str, required=True, help="Path ke file fashion-mnist_test.csv lokal")
args = parser.parse_args()

if not os.path.exists(args.csv_test):
    print(f"Error: File data {args.csv_test} tidak ditemukan!")
    exit()

df = pd.read_csv(args.csv_test)
row = df.iloc[args.index].values
image_np = row[1:].astype(np.uint8).reshape(28, 28)

# Ubah ke Tensor
transform = transforms.ToTensor()
image_tensor = transform(image_np).unsqueeze(0) # Tambah dimensi batch (1, 1, 28, 28)

# 4. Load Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Autoencoder(latent_dim=args.latent_dim).to(device)

if not os.path.exists(args.model):
    print(f"Error: File model {args.model} tidak ditemukan!")
    exit()

model.load_state_dict(torch.load(args.model, map_location=device))
model.eval()

# 5. Proses Inferensi (Rekonstruksi)
with torch.no_grad():
    image_tensor = image_tensor.to(device)
    reconstructed_tensor = model(image_tensor)

# Kembalikan ke numpy untuk disimpan
original_img = image_np
reconstructed_img = (reconstructed_tensor.squeeze().cpu().numpy() * 255).astype(np.uint8)

# 6. Menyimpan Hasil Gambar Sesuai Ketentuan Tugas
plt.imsave("original.png", original_img, cmap='gray')
plt.imsave("reconstructed.png", reconstructed_img, cmap='gray')

# Membuat gambar perbandingan (comparison.png)
fig, axes = plt.subplots(1, 2, figsize=(6, 3))
axes[0].imshow(original_img, cmap='gray')
axes[0].set_title("Original")
axes[0].axis('off')

axes[1].imshow(reconstructed_img, cmap='gray')
axes[1].set_title("Reconstructed")
axes[1].axis('off')

plt.tight_layout()
plt.savefig("comparison.png")
plt.close()

print(f"Berhasil! Gambar indeks {args.index} direkonstruksi.")
print("File tersimpan: original.png, reconstructed.png, comparison.png")