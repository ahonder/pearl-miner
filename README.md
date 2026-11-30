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

Kurulum gerekmez: paket kendi içinde taşınabilir Python'u ve önceden derlenmiş CUDA kernel'lerini içerir.
Rig'e hiçbir ek paket kurulmaz; yalnızca NVIDIA sürücüsü kullanılır.

Flight sheet:
- **Miner:** Custom · **Miner name:** `pearlminer`
- **Installation URL:** `https://raw.githubusercontent.com/ahonder/pearl-miner/dist/pearlminer-1.8.tar.gz`
- **Hash algorithm:** `pearl`
- **Wallet and worker template:** `%WAL%.%WORKER_NAME%`
- **Pool URL:** örn. `stratum+tcp://prl.kryptex.network:7048` (SSL: `stratum+ssl://adres:port`)
- **Extra config arguments** (isteğe bağlı): örn. `--fan 80` (`--n` vermeyin; kart başına otomatik seçilir)

OC'yi HiveOS panelinden yapın; madenci HiveOS'ta OC'ye dokunmaz.

**Desteklenen kartlar:** RTX 30 (sm_86), RTX 40 (sm_89), RTX 50 (sm_120). RTX 50 için NVIDIA sürücüsü ≥ 570.
Her GPU ayrı süreçte çalışır (GPU başına ~0.3 GB RAM). Log: `/var/log/miner/pearlminer/pearlminer.log`.

## Windows

Hazır Windows paketi henüz yok (sırada). Kaynaktan çalıştırmak için: Python 3.12+, `numpy`, `blake3` ve
`pearl_mining` modülü ([pearl-research-labs/pearl](https://github.com/pearl-research-labs/pearl) deposundaki
`py-pearl-mining`, `maturin` ile derlenir). CuPy gerekmez; önceden derlenmiş kernel'ler release paketindeki
`pearlminer/miner/kernels/` klasöründen `miner/kernels/` içine kopyalanır (Windows'ta da aynı dosyalar çalışır).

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
| `--n` | İş büyüklüğü (384'ün katı; verilmezse SM sayısına göre otomatik) |

## Derleme
Paket GitHub Actions ile derlenir (`.github/workflows/build.yml`): kernel'ler nvcc 12.9 ile sm_86/sm_89/sm_120 için,
`pearl_mining` Rust ile, hepsi taşınabilir Python ile birlikte `pearlminer-<sürüm>.tar.gz` olarak release'e eklenir.
Sürüm numarası `VERSION` dosyasındadır.

## Lisans
Bu depodaki kod © Ahmet. Pearl protokol kütüphaneleri kendi lisanslarına tabidir.
