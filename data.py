import xarray as xr

# ========== НАСТРОЙКИ ==========
OUTPUT_PATH = 'C:\Program Files (x86)'   # куда сохранить
RESOLUTION = '0p25'          # '0p25' (оригинал) или '0p5' (ускорение)
YEARS = slice('2014', '2019')   # период: 2014-2019 обучение, 2020 валидация, 2021 тест
# ================================

# 1. Открываем облачный датасет (лениво)
ds = xr.open_zarr(
    'gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr',
    storage_options={'token': 'anon'},
    chunks={'time': 1, 'latitude': 721, 'longitude': 1440}
)

# 2. Выбираем период и уровни
period = ds.sel(time=YEARS, level=[1000, 925, 850, 700])

# 3. Собираем 28 каналов
surface_vars = [
    '2m_temperature', 'mean_sea_level_pressure',
    '10m_u_component_of_wind', '10m_v_component_of_wind',
    'total_precipitation_6hr', 'sea_surface_temperature',
    'total_column_water_vapour', 'total_cloud_cover'
]
upper_vars = ['temperature', 'u_component_of_wind', 'v_component_of_wind',
              'geopotential', 'specific_humidity']

arrays = []
# поверхность
for var in surface_vars:
    arrays.append(period[var])
# верхние уровни
for var in upper_vars:
    da = period[var]
    for lev in [1000, 925, 850, 700]:
        arrays.append(da.sel(level=lev).drop_vars('level'))

ds_28 = xr.concat(arrays, dim='channel')

# имена каналов
channel_names = [
    't2m', 'mslp', 'u10', 'v10', 'tp6h', 'sst', 'tcwv', 'tcc',
    'T1000', 'T925', 'T850', 'T700',
    'U1000', 'U925', 'U850', 'U700',
    'V1000', 'V925', 'V850', 'V700',
    'Z1000', 'Z925', 'Z850', 'Z700',
    'Q1000', 'Q925', 'Q850', 'Q700'
]
ds_28['channel'] = channel_names

# 4. Огрубляем до 0.5° (если нужно)
if RESOLUTION == '0p5':
    ds_28 = ds_28.coarsen(latitude=2, longitude=2, boundary='trim').mean()

# 5. Сохраняем в Zarr (чанки по времени для быстрой загрузки)
ds_28.to_zarr(
    OUTPUT_PATH,
    mode='w',
    encoding={
        'time': {'chunks': 1},
        'channel': {'chunks': 28},
        'latitude': {'chunks': -1},
        'longitude': {'chunks': -1}
    }
)
print(f'Готово! Файл сохранён: {OUTPUT_PATH}')