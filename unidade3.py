"""
================================================================================
PROJETO COMPLETO - TEMA 2: MODELOS GENERATIVOS (GAN vs cGAN)
FASHION-MNIST: SÍNTESE, AVALIAÇÃO E DATA AUGMENTATION (VERSÃO COMPLETA V3)
================================================================================
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, ConcatDataset, Dataset

import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torchvision.utils import make_grid

# 1. Configurações Iniciais e Reprodutibilidade
LEARNING_RATE = 2e-4
Z_DIM = 100
LABEL_SMOOTHING = 1.0
D_UPDATES = 1
BATCH_SIZE = 64
CGAN_EMBED_SIZE = 10

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[+] Dispositivo de execução selecionado: {device}")

# 2. Carregamento e Pré-processamento dos Dados
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # Normaliza imagens para o intervalo [-1, 1]
])

print("[+] Baixando/Carregando a base de dados Fashion-MNIST...")
train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

class_names = ['Camiseta', 'Calça', 'Pullover', 'Vestido', 'Casaco',
               'Sandália', 'Camisa', 'Tênis', 'Bolsa', 'Bota']

# ==============================================================================
# 3. COLLATE_FN CUSTOMIZADO E DATASET SINTÉTICO BULLETPROOF
# ==============================================================================
def custom_collate(batch):
    """
    Função personalizada para empacotar lotes (batches) mistos de dados reais e sintéticos.
    Garante que qualquer mistura de tipos de rótulo (int, Tensor, numpy) seja convertida
    com segurança para torch.LongTensor, evitando o TypeError do PyTorch default_collate.
    """
    imgs = torch.stack([item[0] for item in batch], 0)
    lbls = torch.tensor([int(item[1]) for item in batch], dtype=torch.long)
    return imgs, lbls

class SyntheticDataset(Dataset):
    def __init__(self, imgs, labels):
        self.imgs = imgs
        if isinstance(labels, torch.Tensor):
            self.labels = labels.cpu().tolist()
        else:
            self.labels = list(labels)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        return self.imgs[idx], int(self.labels[idx])

# ==============================================================================
# 4. ARQUITETURAS DA GAN PADRÃO (BASELINE)
# ==============================================================================
class GeneratorGAN(nn.Module):
    def __init__(self, z_dim=Z_DIM):
        super(GeneratorGAN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(True),
            nn.Linear(1024, 1 * 28 * 28),
            nn.Tanh()
        )

    def forward(self, z):
        img = self.fc(z)
        return img.view(img.size(0), 1, 28, 28)

class DiscriminatorGAN(nn.Module):
    def __init__(self):
        super(DiscriminatorGAN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(1 * 28 * 28, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, img):
        flat_img = img.view(img.size(0), -1)
        return self.fc(flat_img)

# ==============================================================================
# 5. ARQUITETURAS DA cGAN (GAN CONDICIONAL POR CLASSE)
# ==============================================================================
class ConditionalGenerator(nn.Module):
    def __init__(self, z_dim=Z_DIM, num_classes=10, embed_size=CGAN_EMBED_SIZE):
        super(ConditionalGenerator, self).__init__()
        self.label_emb = nn.Embedding(num_classes, embed_size)
        input_dim = z_dim + embed_size

        self.fc = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(True),
            nn.Linear(1024, 1 * 28 * 28),
            nn.Tanh()
        )

    def forward(self, z, labels):
        c = self.label_emb(labels)
        x = torch.cat([z, c], dim=1)
        img = self.fc(x)
        return img.view(img.size(0), 1, 28, 28)

class ConditionalDiscriminator(nn.Module):
    def __init__(self, num_classes=10, embed_size=CGAN_EMBED_SIZE):
        super(ConditionalDiscriminator, self).__init__()
        self.label_emb = nn.Embedding(num_classes, embed_size)
        input_dim = (1 * 28 * 28) + embed_size

        self.fc = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, img, labels):
        flat_img = img.view(img.size(0), -1)
        c = self.label_emb(labels)
        x = torch.cat([flat_img, c], dim=1)
        return self.fc(x)

# ==============================================================================
# 6. FUNÇÕES DE TREINAMENTO DAS REDES GENERATIVAS
# ==============================================================================
def train_gan(epochs=20, z_dim=Z_DIM, lr=LEARNING_RATE):
    print("\n[=== Treinando GAN Padrão ===]")
    netG = GeneratorGAN(z_dim).to(device)
    netD = DiscriminatorGAN().to(device)

    criterion = nn.BCEWithLogitsLoss()
    optG = optim.Adam(netG.parameters(), lr=lr, betas=(0.5, 0.999))
    optD = optim.Adam(netD.parameters(), lr=lr, betas=(0.5, 0.999))

    g_losses, d_losses = [], []

    for epoch in range(1, epochs + 1):
        loss_g_elem, loss_d_elem = 0.0, 0.0
        for real_imgs, _ in train_loader:
            batch_size = real_imgs.size(0)
            real_imgs = real_imgs.to(device)

            real_labels = torch.full((batch_size, 1), LABEL_SMOOTHING).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)

            # Treinar Discriminador
            for _ in range(D_UPDATES):
                optD.zero_grad()
                z = torch.randn(batch_size, z_dim).to(device)
                fake_imgs = netG(z)

                out_real = netD(real_imgs)
                out_fake = netD(fake_imgs.detach())

                loss_d = (criterion(out_real, real_labels) + criterion(out_fake, fake_labels)) / 2
                loss_d.backward()
                optD.step()

            # Treinar Gerador
            optG.zero_grad()
            z = torch.randn(batch_size, z_dim).to(device)
            fake_imgs = netG(z)
            out_fake_g = netD(fake_imgs)
            loss_g = criterion(out_fake_g, real_labels)
            loss_g.backward()
            optG.step()

            loss_d_elem += loss_d.item()
            loss_g_elem += loss_g.item()

        avg_g = loss_g_elem / len(train_loader)
        avg_d = loss_d_elem / len(train_loader)
        g_losses.append(avg_g)
        d_losses.append(avg_d)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Época [{epoch:02d}/{epochs:02d}] | Perda D: {avg_d:.4f} | Perda G: {avg_g:.4f}")

    return netG, netD, g_losses, d_losses

def train_cgan(epochs=20, z_dim=Z_DIM, lr=LEARNING_RATE):
    print("\n[=== Treinando cGAN Condicional ===]")
    netG = ConditionalGenerator(z_dim, embed_size=CGAN_EMBED_SIZE).to(device)
    netD = ConditionalDiscriminator(embed_size=CGAN_EMBED_SIZE).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optG = optim.Adam(netG.parameters(), lr=lr, betas=(0.5, 0.999))
    optD = optim.Adam(netD.parameters(), lr=lr, betas=(0.5, 0.999))

    g_losses, d_losses = [], []

    for epoch in range(1, epochs + 1):
        loss_g_elem, loss_d_elem = 0.0, 0.0
        for real_imgs, labels in train_loader:
            batch_size = real_imgs.size(0)
            real_imgs, labels = real_imgs.to(device), labels.to(device)

            real_targets = torch.full((batch_size, 1), LABEL_SMOOTHING).to(device)
            fake_targets = torch.zeros(batch_size, 1).to(device)

            # Treinar Discriminador
            for _ in range(D_UPDATES):
                optD.zero_grad()
                z = torch.randn(batch_size, z_dim).to(device)
                fake_imgs = netG(z, labels)

                out_real = netD(real_imgs, labels)
                out_fake = netD(fake_imgs.detach(), labels)

                loss_d = (criterion(out_real, real_targets) + criterion(out_fake, fake_targets)) / 2
                loss_d.backward()
                optD.step()

            # Treinar Gerador
            optG.zero_grad()
            z = torch.randn(batch_size, z_dim).to(device)
            fake_imgs = netG(z, labels)
            out_fake_g = netD(fake_imgs, labels)
            loss_g = criterion(out_fake_g, real_targets)
            loss_g.backward()
            optG.step()

            loss_d_elem += loss_d.item()
            loss_g_elem += loss_g.item()

        avg_g = loss_g_elem / len(train_loader)
        avg_d = loss_d_elem / len(train_loader)
        g_losses.append(avg_g)
        d_losses.append(avg_d)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Época [{epoch:02d}/{epochs:02d}] | Perda D: {avg_d:.4f} | Perda G: {avg_g:.4f}")

    return netG, netD, g_losses, d_losses

# ==============================================================================
# 7. CLASSIFICADOR CNN E EXPERIMENTO DE DATA AUGMENTATION
# ==============================================================================
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2)
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.fc(self.conv(x).view(x.size(0), -1))

def train_eval_classifier(loader_train, loader_test, epochs=12):
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        model.train()
        for imgs, lbls in loader_train:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), lbls)
            loss.backward()
            optimizer.step()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, lbls in loader_test:
            imgs, lbls = imgs.to(device), lbls.to(device)
            _, predicted = torch.max(model(imgs).data, 1)
            total += lbls.size(0)
            correct += (predicted == lbls.to(device)).sum().item()

    return (correct / total) * 100.0

def run_data_augmentation_experiment(netG_cGAN, num_synth_per_class=1000):
    print("\n[=== Avaliando Data Augmentation com a cGAN ===]")
    subset_10 = Subset(train_dataset, list(range(6000)))  # 10% do conjunto real (6.000 amostras)
    loader_real_10 = DataLoader(subset_10, batch_size=BATCH_SIZE, shuffle=True)
    loader_real_100 = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # GERAÇÃO SINTÉTICA CONDICIONAL
    netG_cGAN.eval()
    synth_imgs, synth_labels = [], []
    with torch.no_grad():
        for c in range(10):
            z = torch.randn(num_synth_per_class, Z_DIM).to(device)
            labels = torch.full((num_synth_per_class,), c, dtype=torch.long).to(device)
            synth_imgs.append(netG_cGAN(z, labels).cpu())
            synth_labels.append(labels.cpu())

    all_imgs = torch.cat(synth_imgs)
    all_labels = torch.cat(synth_labels)
    synth_dataset = SyntheticDataset(all_imgs, all_labels)

    # Dataset combinado usando custom_collate
    loader_combined = DataLoader(
        ConcatDataset([subset_10, synth_dataset]),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=custom_collate
    )

    print("Treinando CNN com 10% de dados reais...")
    acc_10 = train_eval_classifier(loader_real_10, test_loader)
    print(f" -> Acurácia (10% Reais): {acc_10:.2f}%")

    print("Treinando CNN com 10% de dados reais + Sintéticos cGAN...")
    acc_comb = train_eval_classifier(loader_combined, test_loader)
    print(f" -> Acurácia (10% Reais + Sintéticos cGAN): {acc_comb:.2f}%")

    print("Treinando CNN com 100% de dados reais (Benchmark)...")
    acc_100 = train_eval_classifier(loader_real_100, test_loader)
    print(f" -> Acurácia (100% Reais - Benchmark): {acc_100:.2f}%")

    return acc_10, acc_comb, acc_100

# ==============================================================================
# 8. EXECUÇÃO PRINCIPAL DOS EXPERIMENTOS E GERAÇÃO DE VISUALIZAÇÕES
# ==============================================================================
if __name__ == '__main__':
    EPOCHS = 20  # Épocas para rodar no Google Colab

    # Treinamento dos modelos
    netG_gan, netD_gan, gan_g_loss, gan_d_loss = train_gan(epochs=EPOCHS)
    netG_cgan, netD_cgan, cgan_g_loss, cgan_d_loss = train_cgan(epochs=EPOCHS)

    # 1. Gráfico das Curvas de Perda
    plt.figure(figsize=(12, 4.5))
    plt.subplot(1, 2, 1)
    plt.plot(gan_g_loss, label='Gerador GAN', color='#d55e00', linewidth=2)
    plt.plot(gan_d_loss, label='Discriminador GAN', color='#0072b2', linewidth=2)
    plt.title('Curvas de Perda - GAN Padrão')
    plt.xlabel('Época')
    plt.ylabel('Perda (Loss)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)

    plt.subplot(1, 2, 2)
    plt.plot(cgan_g_loss, label='Gerador cGAN', color='#009e73', linewidth=2)
    plt.plot(cgan_d_loss, label='Discriminador cGAN', color='#cc79a7', linewidth=2)
    plt.title('Curvas de Perda - cGAN Condicional')
    plt.xlabel('Época')
    plt.ylabel('Perda (Loss)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

    # 2. Experimento de Data Augmentation
    acc_10, acc_comb, acc_100 = run_data_augmentation_experiment(netG_cgan)

    plt.figure(figsize=(7.5, 4.5))
    bars = plt.bar(['10% Reais', '10% Reais + cGAN', '100% Reais (Benchmark)'],
                   [acc_10, acc_comb, acc_100], color=['#e69f00', '#009e73', '#0072b2'], width=0.5)
    plt.ylabel('Acurácia (%)')
    plt.title('Impacto do Data Augmentation Sintético na Classificação (CNN)')
    plt.ylim(0, 100)
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, height + 1.5, f"{height:.2f}%", ha='center', va='bottom', fontweight='bold')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

    # 3. Grid de Imagens Sintéticas por Classe da cGAN
    netG_cgan.eval()
    with torch.no_grad():
        sample_z = torch.randn(100, Z_DIM).to(device)
        sample_labels = torch.tensor([c for c in range(10) for _ in range(10)]).to(device)
        grid_img = make_grid(netG_cgan(sample_z, sample_labels), nrow=10, normalize=True, value_range=(-1, 1))

        plt.figure(figsize=(9, 9))
        plt.imshow(grid_img.permute(1, 2, 0).cpu().numpy(), cmap='gray')
        plt.title('Amostras Sintéticas da cGAN por Classe (Linhas 0 a 9)')
        plt.axis('off')
        plt.tight_layout()
        plt.show()
