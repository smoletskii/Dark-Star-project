# ====================================================================
# ИССЛЕДОВАНИЕ МИНИМАЛЬНОЙ ВЫБОРКИ ДЛЯ АВТОКОДИРОВЩИКА (синтетика)
# Сжатие float32, настраиваемые размеры
# ====================================================================

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import os
import time

# ----------------------------------------------
# 1. НАСТРОЙКИ ЭКСПЕРИМЕНТА
# ----------------------------------------------
class Config:
    IN_CHANNELS = 11          # 8 наземных + 3 атмосферных слоя
    IMG_HEIGHT = 64
    IMG_WIDTH = 64
    
    LATENT_SPATIAL = 4        # размер скрытого пространства (после свёрток)
    LATENT_DIM = 128          # размер вектора (меняйте для сжатия)
    
    BATCH_SIZE = 16
    EPOCHS = 30
    VAL_SPLIT = 0.2
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    USE_VAE = False
    
    SAMPLE_SIZES = [100, 500, 1000, 2000]
    RUNS_PER_SETTING = 2
    
    OUTPUT_DIR = './ae_synthetic_results'
    os.makedirs(OUTPUT_DIR, exist_ok=True)

cfg = Config()
print(f"🚀 Устройство: {cfg.DEVICE}")
print(f"📦 Вход: {cfg.IN_CHANNELS} каналов, размер {cfg.IMG_HEIGHT}x{cfg.IMG_WIDTH}")

# ----------------------------------------------
# 2. ГЕНЕРАТОР СИНТЕТИЧЕСКИХ ДАННЫХ
# ----------------------------------------------
def generate_synthetic_data(n_samples, n_channels, h, w, noise_scale=0.3):
    data = np.zeros((n_samples, n_channels, h, w), dtype=np.float32)
    x = np.linspace(-1, 1, w)
    y = np.linspace(-1, 1, h)
    xx, yy = np.meshgrid(x, y)
    
    for i in range(n_samples):
        freq_x = np.random.uniform(0.5, 2.0)
        freq_y = np.random.uniform(0.5, 2.0)
        phase_x = np.random.uniform(0, 2*np.pi)
        phase_y = np.random.uniform(0, 2*np.pi)
        amp = np.random.uniform(0.5, 1.5)
        pattern = amp * np.sin(2*np.pi * (freq_x * xx + phase_x)) * np.cos(2*np.pi * (freq_y * yy + phase_y))
        pattern += np.random.randn(h, w) * noise_scale
        for c in range(n_channels):
            shift = np.random.randn() * 0.5
            scale = np.random.uniform(0.8, 1.2)
            data[i, c] = (pattern * scale + shift)
    
    # Нормализация по каждому каналу
    for c in range(n_channels):
        mean = data[:, c, :, :].mean()
        std = data[:, c, :, :].std() + 1e-8
        data[:, c, :, :] = (data[:, c, :, :] - mean) / std
    return torch.tensor(data, dtype=torch.float32)

max_samples = max(cfg.SAMPLE_SIZES) * 2
print(f"⏳ Генерация {max_samples} образцов...")
full_data = generate_synthetic_data(max_samples, cfg.IN_CHANNELS, cfg.IMG_HEIGHT, cfg.IMG_WIDTH)
print(f"✅ Форма данных: {full_data.shape}")

# ----------------------------------------------
# 3. АРХИТЕКТУРА АВТОКОДИРОВЩИКА (исправленная)
# ----------------------------------------------
class WeatherAutoencoder(nn.Module):
    def __init__(self, in_channels, h, w, latent_spatial, latent_dim, use_vae=False):
        super().__init__()
        self.use_vae = use_vae
        self.latent_spatial = latent_spatial
        self.input_h = h
        self.input_w = w
        
        # Энкодер
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((latent_spatial, latent_spatial))
        )
        flat_dim = 256 * latent_spatial * latent_spatial
        
        if use_vae:
            self.fc_mu = nn.Linear(flat_dim, latent_dim)
            self.fc_logvar = nn.Linear(flat_dim, latent_dim)
        else:
            self.fc = nn.Linear(flat_dim, latent_dim)
        
        # Декодер
        self.fc_decode = nn.Linear(latent_dim, 256 * latent_spatial * latent_spatial)
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2,
                               padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )
    
    def encode(self, x):
        x = self.encoder_conv(x)                     # (batch, 256, latent_spatial, latent_spatial)
        x = x.view(x.size(0), -1)                    # (batch, 256*latent_spatial*latent_spatial)
        if self.use_vae:
            return self.fc_mu(x), self.fc_logvar(x)
        else:
            return self.fc(x), None
    
    def reparameterize(self, mu, logvar):
        if self.use_vae and logvar is not None:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu
    
    def decode(self, z):
        z = self.fc_decode(z)                        # (batch, 256*latent_spatial*latent_spatial)
        # Преобразуем в форму (batch, 256, latent_spatial, latent_spatial)
        z = z.view(-1, 256, self.latent_spatial, self.latent_spatial)
        z = self.decoder_conv(z)                     # выход: (batch, in_channels, latent_spatial*8, latent_spatial*8)
        # Интерполяция до исходного размера
        z = nn.functional.interpolate(z, size=(self.input_h, self.input_w), mode='bilinear', align_corners=False)
        return z
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar
    
    def compute_loss(self, x, recon, mu, logvar):
        mse = nn.functional.mse_loss(recon, x, reduction='mean')
        if self.use_vae:
            kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
            return mse + 0.0001 * kl
        else:
            return mse

# ----------------------------------------------
# 4. ФУНКЦИИ ОБУЧЕНИЯ
# ----------------------------------------------
def train_one_model(train_loader, val_loader, cfg):
    model = WeatherAutoencoder(
        in_channels=cfg.IN_CHANNELS,
        h=cfg.IMG_HEIGHT,
        w=cfg.IMG_WIDTH,
        latent_spatial=cfg.LATENT_SPATIAL,
        latent_dim=cfg.LATENT_DIM,
        use_vae=cfg.USE_VAE
    ).to(cfg.DEVICE)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_val_loss = float('inf')
    wait = 0
    patience = 5
    
    for epoch in range(cfg.EPOCHS):
        model.train()
        train_loss = 0
        for batch in train_loader:
            x = batch[0].to(cfg.DEVICE)
            recon, mu, logvar = model(x)
            loss = model.compute_loss(x, recon, mu, logvar)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                x = batch[0].to(cfg.DEVICE)
                recon, mu, logvar = model(x)
                loss = model.compute_loss(x, recon, mu, logvar)
                val_loss += loss.item()
        val_loss /= len(val_loader)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    
    model.load_state_dict(best_state)
    model.to(cfg.DEVICE)
    model.eval()
    with torch.no_grad():
        all_x = torch.cat([b[0] for b in val_loader], dim=0).to(cfg.DEVICE)
        recon, _, _ = model(all_x)
        mse = nn.functional.mse_loss(recon, all_x, reduction='mean').item()
        mae = nn.functional.l1_loss(recon, all_x, reduction='mean').item()
    return mse, mae

# ----------------------------------------------
# 5. ЗАПУСК ЭКСПЕРИМЕНТА
# ----------------------------------------------
results = []
total_samples = full_data.shape[0]

print("\n🔬 Запускисследования...")
for n_train in cfg.SAMPLE_SIZES:
    if n_train > total_samples:
        continue
    print(f"\n📊 Размер выборки: {n_train}")
    mse_list, mae_list = [], []
    for run in range(cfg.RUNS_PER_SETTING):
        print(f"   Повтор {run+1}/{cfg.RUNS_PER_SETTING}...", end=' ', flush=True)
        indices = np.random.permutation(total_samples)[:n_train + int(n_train * cfg.VAL_SPLIT)]
        data_subset = full_data[indices]
        n_val = int(len(data_subset) * cfg.VAL_SPLIT)
        train_data = data_subset[n_val:]
        val_data = data_subset[:n_val]
        train_loader = DataLoader(TensorDataset(train_data), batch_size=cfg.BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(TensorDataset(val_data), batch_size=cfg.BATCH_SIZE, shuffle=False)
        mse, mae = train_one_model(train_loader, val_loader, cfg)
        mse_list.append(mse)
        mae_list.append(mae)
        print(f"MSE={mse:.5f}, MAE={mae:.5f}")
    
    results.append({
        'n_train': n_train,
        'mse_mean': np.mean(mse_list),
        'mse_std': np.std(mse_list),
        'mae_mean': np.mean(mae_list),
        'mae_std': np.std(mae_list)
    })

# ----------------------------------------------
# 6. ВИЗУАЛИЗАЦИЯ
# ----------------------------------------------
input_size = cfg.IN_CHANNELS * cfg.IMG_HEIGHT * cfg.IMG_WIDTH
latent_size = cfg.LATENT_DIM
compression = input_size / latent_size
print(f"\n📦 Сжатие: {compression:.1f}x (вход {input_size} чисел -> латент {latent_size} чисел)")

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
n_train_vals = [r['n_train'] for r in results]
mse_means = [r['mse_mean'] for r in results]
mse_stds = [r['mse_std'] for r in results]
plt.errorbar(n_train_vals, mse_means, yerr=mse_stds, marker='o', capsize=5)
plt.xlabel('Размер выборки')
plt.ylabel('MSE')
plt.title('Качество восстановления')
plt.grid(True)

plt.subplot(1,2,2)
mae_means = [r['mae_mean'] for r in results]
mae_stds = [r['mae_std'] for r in results]
plt.errorbar(n_train_vals, mae_means, yerr=mae_stds, marker='s', capsize=5)
plt.xlabel('Размер выборки')
plt.ylabel('MAE')
plt.title('Абсолютная ошибка')
plt.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(cfg.OUTPUT_DIR, 'quality_vs_samples.png'), dpi=150)
plt.show()

# ----------------------------------------------
# 7. ДЕМОНСТРАЦИЯ ВОССТАНОВЛЕНИЯ
# ----------------------------------------------
print("\n🎨 Демонстрация восстановления...")
# Обучаем на максимальной выборке
n_max = max(cfg.SAMPLE_SIZES)
indices = np.random.permutation(total_samples)[:n_max + int(n_max * cfg.VAL_SPLIT)]
data_subset = full_data[indices]
n_val = int(len(data_subset) * cfg.VAL_SPLIT)
train_data = data_subset[n_val:]
val_data = data_subset[:n_val]
train_loader = DataLoader(TensorDataset(train_data), batch_size=cfg.BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TensorDataset(val_data), batch_size=cfg.BATCH_SIZE, shuffle=False)

final_model = WeatherAutoencoder(
    in_channels=cfg.IN_CHANNELS,
    h=cfg.IMG_HEIGHT,
    w=cfg.IMG_WIDTH,
    latent_spatial=cfg.LATENT_SPATIAL,
    latent_dim=cfg.LATENT_DIM,
    use_vae=cfg.USE_VAE
).to(cfg.DEVICE)

optimizer = torch.optim.Adam(final_model.parameters(), lr=1e-3)
for epoch in range(cfg.EPOCHS):
    final_model.train()
    for batch in train_loader:
        x = batch[0].to(cfg.DEVICE)
        recon, mu, logvar = final_model(x)
        loss = final_model.compute_loss(x, recon, mu, logvar)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

final_model.eval()
with torch.no_grad():
    sample = next(iter(val_loader))[0][:1].to(cfg.DEVICE)
    recon, _, _ = final_model(sample)
    orig = sample[0, 0].cpu().numpy()
    rec = recon[0, 0].cpu().numpy()
    
    fig, axes = plt.subplots(1, 2, figsize=(10,4))
    im1 = axes[0].imshow(orig, cmap='coolwarm')
    axes[0].set_title('Оригинал (канал 0)')
    axes[0].axis('off')
    im2 = axes[1].imshow(rec, cmap='coolwarm')
    axes[1].set_title('Восстановленный')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[0], fraction=0.046)
    plt.colorbar(im2, ax=axes[1], fraction=0.046)
    plt.suptitle(f'Сжатие {compression:.1f}x')
    plt.savefig(os.path.join(cfg.OUTPUT_DIR, 'reconstruction_example.png'), dpi=150)
    plt.show()

print(f"\n✅ Все результаты сохранены в папку '{cfg.OUTPUT_DIR}'")
print("🏁 Исследование завершено!")

            