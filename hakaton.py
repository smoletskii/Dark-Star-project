# ====================================================================
# ИССЛЕДОВАНИЕ МИНИМАЛЬНОЙ ВЫБОРКИ ДЛЯ АВТОКОДИРОВЩИКА
# ЗАГРУЗКА ИЗ NetCDF (С АВТОПОИСКОМ) ИЛИ СИНТЕТИКА
# ====================================================================
from google.colab import drive
drive.mount('/content/drive')
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
import xarray as xr
import os
import glob
import warnings
warnings.filterwarnings('ignore')

# ----------------------------------------------
# 1. НАСТРОЙКИ
# ----------------------------------------------
class Config:
    # Путь к файлу — можно оставить как есть, но код попытается найти его автоматически
    DATA_PATH = '/content/drive/My Drive/era5_28ch_2014_2019_0p5.nc'
    
    LATENT_SPATIAL = 4
    LATENT_DIM = 128
    BATCH_SIZE = 16
    EPOCHS = 30
    VAL_SPLIT = 0.2
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    SAMPLE_SIZES = [100, 500, 1000, 2000]
    RUNS_PER_SETTING = 2
    OUTPUT_DIR = './ae_results'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Флаг: использовать синтетику, если файл не найден
    USE_SYNTHETIC_IF_MISSING = True   # если True, то при отсутствии файла генерируем синтетику

cfg = Config()
print(f"🚀 Устройство: {cfg.DEVICE}")

# ----------------------------------------------
# 2. ПОДКЛЮЧЕНИЕ DRIVE И ПОИСК ФАЙЛА
# ----------------------------------------------
def find_netcdf_file(path):
    """Проверяет, существует ли файл. Если нет — ищет .nc в папке 'My Drive'."""
    if os.path.exists(path):
        return path
    print(f"⚠️ Файл не найден по пути: {path}")
    # Попробуем найти любой .nc файл в папке My Drive
    drive_root = '/content/drive/My Drive/'
    if os.path.exists(drive_root):
        nc_files = glob.glob(os.path.join(drive_root, '*.nc'))
        if nc_files:
            print(f"🔍 Найдены .nc-файлы в Google Drive: {nc_files}")
            # Берём первый
            return nc_files[0]
    return None

# Пытаемся подключить диск (если ещё не подключён)
try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    print("Не Colab-среда, пропускаем монтирование диска.")

# Ищем файл
file_path = find_netcdf_file(cfg.DATA_PATH)

# ----------------------------------------------
# 3. ЗАГРУЗКА ДАННЫХ (NetCDF или синтетика)
# ----------------------------------------------
def load_netcdf(path):
    print(f"📂 Загрузка данных из {path} ...")
    ds = xr.open_dataset(path)
    if 'weather' in ds.data_vars:
        data_array = ds['weather'].values
    else:
        # Объединяем все переменные, кроме координат
        vars_to_stack = [var for var in ds.data_vars if var not in ['time', 'latitude', 'longitude', 'level']]
        if not vars_to_stack:
            raise ValueError("Не найдено переменных для объединения.")
        stacked = xr.concat([ds[var] for var in vars_to_stack], dim='channel')
        data_array = stacked.values
    data = data_array.astype(np.float32)
    if data.ndim != 4:
        raise ValueError(f"Ожидается 4 измерения, получено {data.ndim}")
    data = np.nan_to_num(data, nan=0.0)
    # Нормализация
    for c in range(data.shape[1]):
        mean = data[:, c, :, :].mean()
        std = data[:, c, :, :].std() + 1e-8
        data[:, c, :, :] = (data[:, c, :, :] - mean) / std
    tensor = torch.tensor(data, dtype=torch.float32)
    print(f"✅ Данные загружены. Форма: {tensor.shape}")
    return tensor

def generate_synthetic_data(n_samples, n_channels, h, w, noise=0.3):
    """Генератор синтетических данных (запасной вариант)"""
    print(f"⏳ Генерируем {n_samples} синтетических образцов...")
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
        pattern =amp * np.sin(2*np.pi * (freq_x * xx + phase_x)) * np.cos(2*np.pi * (freq_y * yy + phase_y))
        pattern += np.random.randn(h, w) * noise
        for c in range(n_channels):
            shift = np.random.randn() * 0.5
            scale = np.random.uniform(0.8, 1.2)
            data[i, c] = (pattern * scale + shift)
    for c in range(n_channels):
        mean = data[:, c, :, :].mean()
        std = data[:, c, :, :].std() + 1e-8
        data[:, c, :, :] = (data[:, c, :, :] - mean) / std
    return torch.tensor(data, dtype=torch.float32)

# Определяем, загружать ли реальные данные или генерировать синтетику
if file_path is not None:
    try:
        full_data = load_netcdf(file_path)
        print("✅ Используются реальные данные из NetCDF.")
        data_source = 'netcdf'
    except Exception as e:
        print(f"❌ Ошибка загрузки NetCDF: {e}")
        if cfg.USE_SYNTHETIC_IF_MISSING:
            print("Переключаемся на синтетические данные...")
            # Используем параметры из конфига (или задаём разумные)
            # Мы не знаем размерность, задаём стандартную: 11 каналов, 64x64
            cfg.IN_CHANNELS = 11
            cfg.IMG_HEIGHT = 64
            cfg.IMG_WIDTH = 64
            max_samples = max(cfg.SAMPLE_SIZES) * 2
            full_data = generate_synthetic_data(max_samples, cfg.IN_CHANNELS, cfg.IMG_HEIGHT, cfg.IMG_WIDTH)
            data_source = 'synthetic'
        else:
            raise
else:
    if cfg.USE_SYNTHETIC_IF_MISSING:
        print("Файл не найден. Используем синтетические данные.")
        cfg.IN_CHANNELS = 11
        cfg.IMG_HEIGHT = 64
        cfg.IMG_WIDTH = 64
        max_samples = max(cfg.SAMPLE_SIZES) * 2
        full_data = generate_synthetic_data(max_samples, cfg.IN_CHANNELS, cfg.IMG_HEIGHT, cfg.IMG_WIDTH)
        data_source = 'synthetic'
    else:
        raise FileNotFoundError(f"Файл {cfg.DATA_PATH} не найден, и синтетика отключена.")

# Обновляем параметры конфигурации (если они не были установлены)
if not hasattr(cfg, 'IN_CHANNELS'):
    cfg.IN_CHANNELS = full_data.shape[1]
if not hasattr(cfg, 'IMG_HEIGHT'):
    cfg.IMG_HEIGHT = full_data.shape[2]
if not hasattr(cfg, 'IMG_WIDTH'):
    cfg.IMG_WIDTH = full_data.shape[3]

print(f"📦 Вход: {cfg.IN_CHANNELS} каналов, размер {cfg.IMG_HEIGHT}x{cfg.IMG_WIDTH}")
print(f"📊 Всего временных срезов: {full_data.shape[0]}")

# ----------------------------------------------
# 4. АРХИТЕКТУРА АВТОКОДИРОВЩИКА
# ----------------------------------------------
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.latent_spatial = cfg.LATENT_SPATIAL
        self.h = cfg.IMG_HEIGHT
        self.w = cfg.IMG_WIDTH
        self.encoder = nn.Sequential(
            nn.Conv2d(cfg.IN_CHANNELS, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((self.latent_spatial, self.latent_spatial))
        )
        self.enc_flat = 256 * self.latent_spatial * self.latent_spatial
        self.fc = nn.Linear(self.enc_flat, cfg.LATENT_DIM)
        self.fc_decode = nn.Linear(cfg.LATENT_DIM, 256 * self.latent_spatial * self.latent_spatial)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, cfg.IN_CHANNELS, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )
    
    def forward(self, x):
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        z = self.fc(x)
        z = self.fc_decode(z)
        z = z.view(-1, 256, self.latent_spatial, self.latent_spatial)
        z = self.decoder(z)
        z = nn.functional.interpolate(z, size=(self.h, self.w), mode='bilinear', align_corners=False)
        return z

# ----------------------------------------------
#5. ОБУЧЕНИЕ
# ----------------------------------------------
def train_one_model(train_loader, val_loader):
    model = Autoencoder().to(cfg.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_val_loss = float('inf')
    wait = 0
    patience = 5
    for epoch in range(cfg.EPOCHS):
        model.train()
        train_loss = 0
        for batch in train_loader:
            x = batch[0].to(cfg.DEVICE)
            recon = model(x)
            loss = nn.MSELoss()(recon, x)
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
                recon = model(x)
                loss = nn.MSELoss()(recon, x)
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
        recon = model(all_x)
        mse = nn.MSELoss()(recon, all_x).item()
        mae = nn.L1Loss()(recon, all_x).item()
    return mse, mae

# ----------------------------------------------
# 6. ЗАПУСК ЭКСПЕРИМЕНТА
# ----------------------------------------------
results = []
total = full_data.shape[0]
print("\n🔬 Запуск исследования...")
for n_train in cfg.SAMPLE_SIZES:
    if n_train > total:
        print(f"⚠️ Пропускаем {n_train} (доступно {total})")
        continue
    print(f"\n📊 Размер выборки: {n_train}")
    mse_list, mae_list = [], []
    for run in range(cfg.RUNS_PER_SETTING):
        print(f"   Повтор {run+1}/{cfg.RUNS_PER_SETTING}...", end=' ', flush=True)
        idx = np.random.permutation(total)[:n_train + int(n_train * cfg.VAL_SPLIT)]
        subset = full_data[idx]
        n_val = int(len(subset) * cfg.VAL_SPLIT)
        train_data = subset[n_val:]
        val_data = subset[:n_val]
        train_loader = DataLoader(TensorDataset(train_data), batch_size=cfg.BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(TensorDataset(val_data), batch_size=cfg.BATCH_SIZE, shuffle=False)
        mse, mae = train_one_model(train_loader, val_loader)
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
# 7. ВИЗУАЛИЗАЦИЯ
# ----------------------------------------------
input_size = cfg.IN_CHANNELS * cfg.IMG_HEIGHT * cfg.IMG_WIDTH
compression = input_size / cfg.LATENT_DIM
print(f"\n📦 Сжатие: {compression:.1f}x (вход {input_size} -> латент {cfg.LATENT_DIM})")

plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
n_vals = [r['n_train'] for r in results]
plt.errorbar(n_vals, [r['mse_mean'] for r in results], yerr=[r['mse_std'] for r in results], marker='o', capsize=5)
plt.xlabel('Размер выборки')
plt.ylabel('MSE')
plt.grid(True)
plt.title('Среднеквадратичная ошибка')

plt.subplot(1,2,2)
plt.errorbar(n_vals, [r['mae_mean'] for r in results], yerr=[r['mae_std'] for r in results], marker='s', capsize=5)
plt.xlabel('Размер выборки')
plt.ylabel('MAE')
plt.grid(True)
plt.title('Средняя абсолютная ошибка')
plt.tight_layout()
plt.savefig(os.path.join(cfg.OUTPUT_DIR, 'quality_vs_samples.png'), dpi=150)
plt.show()

# ----------------------------------------------
# 8. ПРИМЕР ВОССТАНОВЛЕНИЯ
# ----------------------------------------------
print("\n🎨 Демонстрация восстановления...")
n_max = min(max(cfg.SAMPLE_SIZES),total)
idx = np.random.permutation(total)[:n_max + int(n_max * cfg.VAL_SPLIT)]
subset = full_data[idx]
n_val = int(len(subset) * cfg.VAL_SPLIT)
train_data = subset[n_val:]
val_data = subset[:n_val]
train_loader = DataLoader(TensorDataset(train_data), batch_size=cfg.BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TensorDataset(val_data), batch_size=cfg.BATCH_SIZE, shuffle=False)

final_model = Autoencoder().to(cfg.DEVICE)
optimizer = torch.optim.Adam(final_model.parameters(), lr=1e-3)
for epoch in range(cfg.EPOCHS):
    final_model.train()
    for batch in train_loader:
        x = batch[0].to(cfg.DEVICE)
        recon = final_model(x)
        loss = nn.MSELoss()(recon, x)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

final_model.eval()
with torch.no_grad():
    sample = next(iter(val_loader))[0][:1].to(cfg.DEVICE)
    recon = final_model(sample)
    orig = sample[0, 0].cpu().numpy()
    rec = recon[0, 0].cpu().numpy()
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.imshow(orig, cmap='coolwarm')
    plt.title('Оригинал (канал 0)')
    plt.axis('off')
    plt.subplot(1,2,2)
    plt.imshow(rec, cmap='coolwarm')
    plt.title('Восстановленный')
    plt.axis('off')
    plt.suptitle(f'Сжатие {compression:.1f}x')
    plt.savefig(os.path.join(cfg.OUTPUT_DIR, 'reconstruction_example.png'), dpi=150)
    plt.show()

print(f"\n✅ Результаты сохранены в '{cfg.OUTPUT_DIR}'")
print(f"📊 Источник данных: {data_source}")
print("🏁 Исследование завершено!")