# =====================================================================
# ПОТОКОВАЯ ОПТИМИЗАЦИЯ .NC → .ZARR (с align_chunks=True)
# =====================================================================

!pip install -q xarray netCDF4 zarr dask gcsfs

import xarray as xr
import os
import time
import numpy as np
import dask
from dask.diagnostics import ProgressBar
from google.colab import drive
drive.mount('/content/drive')

# ========== НАСТРОЙКИ ==========
INPUT_PATH = '/content/drive/My Drive/era5_28ch_2014_2019_0p5.nc'
OUTPUT_NAME = 'optimized_' + os.path.basename(INPUT_PATH).replace('.nc', '.zarr')
OUTPUT_PATH = os.path.join(os.path.dirname(INPUT_PATH), OUTPUT_NAME)

COMPRESSION_LEVEL = 5
CHUNK_TIME = 100
CHUNK_LAT = 180
CHUNK_LON = 180
CONVERT_TO_FLOAT32 = True
COARSEN_FACTOR = 1
# ================================

print(f"📂 Исходный файл: {INPUT_PATH}")
print(f"📁 Оптимизированный Zarr: {OUTPUT_PATH}")

# --- 1. Открываем с чанками, совпадающими с будущей записью ---
# Чтобы избежать предупреждения о несовпадении чанков, задаём те же размеры.
print("⏳ Открытие файла с чанками...")
ds = xr.open_dataset(
    INPUT_PATH,
    chunks={
        'time': CHUNK_TIME,
        'latitude': CHUNK_LAT,
        'longitude': CHUNK_LON,
        'channel': 28   # если есть размерность channel, укажем её
    }
)

# --- 2. Уменьшаем разрешение (если нужно) ---
if COARSEN_FACTOR > 1:
    print(f"⏳ Уменьшение разрешения в {COARSEN_FACTOR} раза...")
    ds = ds.coarsen(latitude=COARSEN_FACTOR, longitude=COARSEN_FACTOR, boundary='trim').mean()

# --- 3. Конвертация в float32 ---
if CONVERT_TO_FLOAT32:
    print("⏳ Конвертация float64 → float32...")
    for var in ds.data_vars:
        if ds[var].dtype == 'float64':
            ds[var] = ds[var].astype('float32')

# --- 4. Настройка кодировки для Zarr ---
encoding = {}
for var in ds.data_vars:
    dims = ds[var].dims
    chunks = []
    for dim in dims:
        if dim == 'time':
            chunks.append(CHUNK_TIME)
        elif dim == 'latitude':
            chunks.append(CHUNK_LAT)
        elif dim == 'longitude':
            chunks.append(CHUNK_LON)
        else:
            # Для остальных размерностей используем полный размер
            chunks.append(ds[var].sizes[dim])
    encoding[var] = {'chunks': tuple(chunks)}
    print(f"   {var}: dims={dims}, chunks={tuple(chunks)}")

print("📦 Начинаем запись в Zarr с выравниванием чанков...")
start = time.time()

with ProgressBar():
    ds.to_zarr(
        OUTPUT_PATH,
        mode='w',
        encoding=encoding,
        compute=True,
        align_chunks=True   # <--- ключевой параметр, разрешает перестройку чанков
    )

elapsed = time.time() - start
print(f"✅ Запись завершена за {elapsed/60:.1f} мин.")

# --- 5. Размер ---
total_size = 0
for dirpath, dirnames, filenames in os.walk(OUTPUT_PATH):
    for f in filenames:
        fp = os.path.join(dirpath, f)
        total_size += os.path.getsize(fp)
size_gb = total_size / (1024**3)
print(f"💾 Размер архива: {size_gb:.2f} ГБ")

# --- 6. Проверка ---
print("🔍 Проверка целостности...")
test_ds = xr.open_zarr(OUTPUT_PATH)
print("✅ Zarr успешно открыт.")
print(f"   Размеры: {dict(test_ds.dims)}")
test_ds.close()

print("\n🎉 Готово! Оптимизированный файл в формате Zarr лежит рядом с исходным.")
from google.colab import drive
drive.mount('/content/drive')
# ====================================================================
# МИНИМАЛЬНОЕ ИССЛЕДОВАНИЕ АВТОКОДИРОВЩИКА (для стабильной работы)
# Данные: синтетические, 64x64, 8 каналов, 2000 образцов
# Модель: лёгкая, обучение на CPU за 5 минут
# ====================================================================

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
import os
import warnings
warnings.filterwarnings('ignore')

# ----------------------------------------------
# 1. НАСТРОЙКИ (максимально экономичные)
# ----------------------------------------------
class Config:
    # Размеры данных (маленькие, чтобы быстро)
    IN_CHANNELS = 8          # только поверхностные поля (t2m, mslp и др.)
    IMG_SIZE = 64            # 64x64 — быстро и наглядно
    TOTAL_SAMPLES = 2000     # всего данных
    
    # Модель (маленькая)
    LATENT_SPATIAL = 2       # 2x2 после пулинга
    LATENT_DIM = 32          # сильное сжатие (64*64*8 / 32 = 1024x)
    BASE_FILTERS = 8         # очень мало фильтров
    
    # Обучение
    BATCH_SIZE = 32
    EPOCHS = 10              # мало эпох для скорости
    VAL_SPLIT = 0.2
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    SAMPLE_SIZES = [50, 200, 500]   # маленькие выборки
    RUNS_PER_SETTING = 1
    PATIENCE = 2
    
    OUTPUT_DIR = './ae_light'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.random.seed(42)
    torch.manual_seed(42)

cfg = Config()
print(f"🚀 Устройство: {cfg.DEVICE}")

# ----------------------------------------------
# 2. ГЕНЕРАЦИЯ СИНТЕТИЧЕСКИХ ДАННЫХ
# ----------------------------------------------
def generate_data(n, c, h, w):
    """Быстрая генерация с пространственной структурой"""
    data = np.zeros((n, c, h, w), dtype=np.float32)
    x = np.linspace(-1, 1, w)
    y = np.linspace(-1, 1, h)
    xx, yy = np.meshgrid(x, y)
    for i in range(n):
        # случайный паттерн
        freq = np.random.uniform(0.3, 1.2)
        phase = np.random.uniform(0, 2*np.pi)
        pattern = np.sin(2*np.pi * (freq * (xx + yy) + phase))
        pattern += 0.3 * np.random.randn(h, w)
        for ch in range(c):
            data[i, ch] = pattern * np.random.uniform(0.8, 1.2) + np.random.randn() * 0.2
    # нормализация по каналам
    for ch in range(c):
        m = data[:, ch, :, :].mean()
        s = data[:, ch, :, :].std() + 1e-8
        data[:, ch, :, :] = (data[:, ch, :, :] - m) / s
    return torch.tensor(data, dtype=torch.float32)

full_data = generate_data(cfg.TOTAL_SAMPLES, cfg.IN_CHANNELS, cfg.IMG_SIZE, cfg.IMG_SIZE)
total = full_data.shape[0]
print(f"✅ Данные: {full_data.shape}")

# ----------------------------------------------
# 3. ЛЁГКАЯ МОДЕЛЬ
# ----------------------------------------------
class TinyAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.latent_spatial = cfg.LATENT_SPATIAL
        self.h = self.w = cfg.IMG_SIZE
        f = cfg.BASE_FILTERS
        self.encoder = nn.Sequential(
            nn.Conv2d(cfg.IN_CHANNELS, f, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(f, f*2, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(f*2, f*4, 4, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((self.latent_spatial, self.latent_spatial))
        )
        flat = f*4 * self.latent_spatial * self.latent_spatial
        self.fc = nn.Linear(flat, cfg.LATENT_DIM)
        self.fc_decode = nn.Linear(cfg.LATENT_DIM, flat)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(f*4, f*2, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(f*2, f, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(f, cfg.IN_CHANNELS, 4, 2, 1),
            nn.Tanh()
        )
    
    def forward(self, x):
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        z = self.fc(x)
        z = self.fc_decode(z)
        z = z.view(-1, cfg.BASE_FILTERS*4, self.latent_spatial, self.latent_spatial)
        z = self.decoder(z)
        z = nn.functional.interpolate(z, size=(self.h, self.w),mode='bilinear', align_corners=False)
        return z

# ----------------------------------------------
# 4. ФУНКЦИЯ ОБУЧЕНИЯ (одна модель)
# ----------------------------------------------
def train_one(train_loader, val_loader):
    model = TinyAutoencoder().to(cfg.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_loss = float('inf')
    wait = 0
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
        # валидация
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                x = batch[0].to(cfg.DEVICE)
                recon = model(x)
                loss = nn.MSELoss()(recon, x)
                val_loss += loss.item()
        val_loss /= len(val_loader)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= cfg.PATIENCE:
                break
    model.load_state_dict(best_state)
    model.to(cfg.DEVICE)
    model.eval()
    with torch.no_grad():
        all_x = torch.cat([b[0] for b in val_loader], dim=0).to(cfg.DEVICE)
        recon = model(all_x)
        mse = nn.MSELoss()(recon, all_x).item()
        mae = nn.L1Loss()(recon, all_x).item()
    return mse, mae, model

# ----------------------------------------------
# 5. ЗАПУСК ЭКСПЕРИМЕНТА
# ----------------------------------------------
results = []
print("\n🔬 Запуск исследования...")
for n_train in cfg.SAMPLE_SIZES:
    if n_train > total:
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
        mse, mae, _ = train_one(train_loader, val_loader)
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
input_size = cfg.IN_CHANNELS * cfg.IMG_SIZE * cfg.IMG_SIZE
compression = input_size / cfg.LATENT_DIM
print(f"\n📦 Сжатие: {compression:.1f}x (вход {input_size} -> латент {cfg.LATENT_DIM})")

plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
n_vals = [r['n_train'] for r in results]
plt.errorbar(n_vals, [r['mse_mean'] for r in results], yerr=[r['mse_std'] for r in results], marker='o', capsize=5)
plt.xlabel('Размер выборки')
plt.ylabel('MSE')
plt.grid(True)
plt.title('MSE на валидации')

plt.subplot(1,2,2)
plt.errorbar(n_vals, [r['mae_mean'] for r in results], yerr=[r['mae_std'] for r in results], marker='s', capsize=5)
plt.xlabel('Размер выборки')
plt.ylabel('MAE')
plt.grid(True)
plt.title('MAE на валидации')
plt.tight_layout()
plt.savefig(os.path.join(cfg.OUTPUT_DIR, 'quality.png'), dpi=150)
plt.show()

# ----------------------------------------------
# 7. ПРИМЕР ВОССТАНОВЛЕНИЯ
# ----------------------------------------------
print("\n🎨 Демонстрация восстановления...")
# Обучим финальную модель намаксимальной выборке
n_max = min(max(cfg.SAMPLE_SIZES), total)
idx = np.random.permutation(total)[:n_max + int(n_max * cfg.VAL_SPLIT)]
subset = full_data[idx]
n_val = int(len(subset) * cfg.VAL_SPLIT)
train_data = subset[n_val:]
val_data = subset[:n_val]
train_loader = DataLoader(TensorDataset(train_data), batch_size=cfg.BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TensorDataset(val_data), batch_size=cfg.BATCH_SIZE, shuffle=False)

final_model = TinyAutoencoder().to(cfg.DEVICE)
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
    plt.savefig(os.path.join(cfg.OUTPUT_DIR, 'reconstruction.png'), dpi=150)
    plt.show()

print(f"\n✅ Результаты в '{cfg.OUTPUT_DIR}'")
print("🏁 Исследование завершено!")