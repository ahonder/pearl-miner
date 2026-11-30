# Pearl Madenci (PRL GPU Miner)

NVIDIA GPU'lar için Pearl (PRL) madencisi. Kryptex vb. stratum havuzlarıyla çalışır, Windows ve HiveOS destekler.

## Performans (ölçülen)

| Kart | Ayar | Hız | Güç | Verim |
|---|---|---|---|---|
| RTX 3080 Ti | 1650 MHz kilit / 810 bellek / +225 ofset | ~105.6 TH/s | ~190 W | 0.556 TH/W |
| RTX 3080 Ti | 1625 / 810 / +195 | ~103.1 TH/s | ~183 W | 0.561 TH/W |

Diğer kartlar (RTX 30/40/50) henüz ölçülmedi.

## Özellikler
- Tensör çekirdeği (int8 MMA) üzerinde özel yazılmış CUDA çekirdeği
- Her GPU için ayrı süreç (HiveOS), otomatik yeniden başlatma
- Havuz seçimi: `--pool stratum+tcp://adres:port` (SSL: `stratum+ssl://`)
- Dev fee: %1

## HiveOS

1. Paket linki (Installation URL):
   `https://raw.githubusercontent.com/ahonder/pearl-miner/main/dist/pearlminer-1.1.tar.gz`
2. İlk kurulumu bir kez elle yapın (pearl_mining modülü rig üzerinde derlenir, 20-40 dk sürebilir):
   ```bash
   cd /hive/miners/custom && wget https://raw.githubusercontent.com/ahonder/pearl-miner/main/dist/pearlminer-1.1.tar.gz && tar -xzf pearlminer-*.tar.gz
   cd pearlminer && ./setup.sh
   ```
3. Flight sheet:
   - **Miner:** Custom · **Miner name:** `pearlminer`
   - **Installation URL:** yukarıdaki link
   - **Hash algorithm:** `pearl`
   - **Wallet and worker template:** `%WAL%.%WORKER_NAME%`
   - **Pool URL:** örn. `stratum+tcp://prl.kryptex.network:7048`
   - **Extra config arguments** (isteğe bağlı): örn. `--n 7680`
4. OC'yi HiveOS panelinden yapın; madenci HiveOS'ta OC'ye dokunmaz.

**Gereksinimler:** NVIDIA sürücüsü (RTX 50 serisi için ≥ 570), GPU başına ~0.6 GB RAM, ~3 GB disk, ilk kurulumda internet.

Log: `/var/log/miner/pearlminer/pearlminer.log` (satırlar `[GPU0]`, `[GPU1]`… ile başlar).

## Windows

Gereksinim: Python 3.12+, `cupy-cuda12x[ctk]`, `numpy`, `blake3`, `nvidia-ml-py` ve `pearl_mining` modülü
([pearl-research-labs/pearl](https://github.com/pearl-research-labs/pearl) deposundaki `py-pearl-mining`, `maturin` ile derlenir).

`windows/run_miner.bat` dosyasının üstündeki ayarları düzenleyin:
```bat
set POOL=stratum+tcp://prl.kryptex.network:7048
set WALLET=<cüzdan adresiniz>
set WORKER=PC
set OC=--core-lock 1625 --mem-lock 810 --core-offset 195 --fan 99
```
Bat dosyası `miner/` klasöründeki dosyalarla aynı klasörde çalıştırılmalıdır; OC için yönetici izni ister.

## Parametreler

| Parametre | Açıklama |
|---|---|
| `--pool` | Havuz adresi (`stratum+tcp://host:port`, `stratum+ssl://host:port` ya da `host:port`) |
| `--wallet`, `--worker` | Cüzdan ve işçi adı |
| `--gpu` | GPU numarası (varsayılan 0) |
| `--core-lock`, `--mem-lock` | Çekirdek / bellek saat kilidi (MHz) |
| `--core-offset` | Çekirdek saat ofseti (MHz, Windows) |
| `--power-limit`, `--fan` | Güç limiti (W), sabit fan (%) |
| `--n` | İş büyüklüğü (384'ün katı, varsayılan 7680) |

## Lisans
Bu depodaki kod © Ahmet. Pearl protokol kütüphaneleri kendi lisanslarına tabidir.
