# Pearl Madenci (PRL GPU Miner)

NVIDIA ekran kartları için **Pearl (PRL)** madencisi. Kryptex gibi stratum havuzlarıyla çalışır; **HiveOS** ve **Windows** paketleri hazırdır, kurulum gerektirmez.

- Kazım motoru: açık kaynak **llmjob** CUDA çekirdeği (MIT), gürültüyü çip üstünde üreten **rotasyon katlaması** (RTX 30 / 40 / 50)
- Açılışta **kalibrasyon** (RTX 50): iki katlama biçimi ölçülür, watt başına en verimlisi seçilir
- Eski motor (`--motor eski`) yedek olarak pakette; yeni motor açılamazsa madenci kendiliğinden ona döner
- Her kart ayrı süreçte çalışır; bir kart çökerse yalnızca o kart 10 sn sonra yeniden başlar
- Bulunan her çözüm, havuza gönderilmeden önce madencinin içinde Pearl'ün resmi doğrulayıcısıyla kontrol edilir
- Dev fee: **%1**

## İndirme

Son sürüm **[Releases](https://github.com/ahonder/pearl-miner/releases/latest)** sayfasında (HiveOS `.tar.gz` ve Windows `.zip`).

| Paket | Bağlantı |
|---|---|
| HiveOS (Installation URL) | `https://raw.githubusercontent.com/ahonder/pearl-miner/dist/pearlminer-2.03.tar.gz` |
| Windows (zip) | `https://raw.githubusercontent.com/ahonder/pearl-miner/dist/pearlminer-win-2.03.zip` |

`dist` dalındaki `README.txt` her zaman en son sürümün bağlantılarını gösterir.

## Ölçülen hızlar

Tek bir rig'de (11 kart, HiveOS), sürüm 1.97, `--rot-k 32768`, madencinin kendi ölçümü:

| Kart | HiveOS OC (panel değerleri: çekirdek, bellek) | Hız | Güç |
|---|---|---|---|
| RTX 3060 12 GB | 225 / 1695, 810 | **47.9 TH/s** | 70–78 W |
| RTX 5060 Ti 8 GB | 475 / 2800, 810 | **101.7 TH/s** | 101–109 W |
| RTX 5070 Ti 16 GB | 475 / 2800, 810 | **197.7 TH/s** | 185–188 W |
| **Rig toplamı** (3× 3060, 4× 5060 Ti, 4× 5070 Ti) | | **1341 TH/s** | 1389 W |

Eski bir sürümde RTX 3080 Ti ile ~105 TH/s (~190 W) ölçülmüştü; RTX 40 serisi henüz ölçülmedi. Hız; OC'ye, güç limitine ve sürücüye göre değişir. Havuzun gösterdiği hız payların rastgeleliği yüzünden kısa sürede dalgalanır; karşılaştırma için en az 1 saatlik ortalamaya bakın.

## HiveOS

Paket kendi içinde taşınabilir Python'u ve önceden derlenmiş CUDA çekirdeklerini taşır; rig'e hiçbir şey kurulmaz, yalnızca NVIDIA sürücüsü kullanılır.

Flight sheet:
- **Miner:** Custom · **Miner name:** `pearlminer`
- **Installation URL:** `https://raw.githubusercontent.com/ahonder/pearl-miner/dist/pearlminer-2.03.tar.gz`
- **Hash algorithm:** `pearl`
- **Wallet and worker template:** `%WAL%.%WORKER_NAME%`
- **Pool URL:** örn. `stratum+tcp://prl.kryptex.network:7048` (SSL için `stratum+ssl://prl.kryptex.network:8048`)
- **Extra config arguments:** boş bırakılabilir. İsteğe bağlı ayarlar aşağıdaki "Extra config ayarları" bölümünde

OC'yi HiveOS panelinden yapın; madenci HiveOS'ta OC'ye dokunmaz.
Log: `/var/log/miner/pearlminer/pearlminer.log`. HiveOS paneline kart başına hız, sıcaklık, fan ve kabul/red bilgisi gider.

Açılıştan ~1 dakika sonra RTX 50 kartları birkaç dakika kalibre edilir (`Kart kalibre ediliyor...`); bu sırada hız biraz dalgalanabilir.

### Extra config ayarları

| Ayar | Değerler | Açıklama |
|---|---|---|
| `--rot-k` | `16384`, **`32768`** (varsayılan), `65536` | Rotasyon katlamasının k'si. Küçük k: küçük kanıt, havuz payı daha hızlı doğrular (daha az bayat pay), iş geçişi kısalır; büyük k: biraz daha yüksek hız |
| `--bicim` | **`verim`** (varsayılan), `hiz`, `192`, `96` | RTX 50 katlama biçimi: `verim` watt başına en iyisini, `hiz` en hızlısını seçer; `192` / `96` kalibrasyonsuz sabitler |
| `--katlama` | **`rot`** (varsayılan), `normal` | `normal`: llmjob'un k=2048 katlaması (havuz yanıtı en hızlı, hız ~%23 düşük) |
| `--motor` | **`oto`** (varsayılan), `llmjob`, `eski` | `eski`: önceki sürümlerin çekirdekleri (`--k` ile k seçilir) |

Rig ölçümü (aynı OC): `--rot-k 16384` 1333 TH/s, havuz yanıtı ~150 ms · `--rot-k 32768` 1341 TH/s, ~195 ms · `--rot-k 65536` ~1345 TH/s, ~280 ms.

Örnek: `--rot-k 65536 --bicim 96`

## Windows

Kurulum gerekmez; güncel NVIDIA sürücüsü yeterlidir.

1. `pearlminer-win-<sürüm>.zip` dosyasını indirip bir klasöre açın (`pearlminer.exe`, `pearlminer.bat`, `OKU-BENI.txt`).
2. `pearlminer.bat` dosyasını Not Defteri ile açıp ayarları yazın:
```bat
set POOL=stratum+tcp://prl.kryptex.network:7048
set WALLET=<cüzdan adresiniz>
set WORKER=%COMPUTERNAME%
rem isteğe bağlı OC (tüm kartlara):
set OC=--core-lock 1650 --mem-lock 810 --core-offset 195 --fan 90
rem yalnızca bazı kartlar (boş = hepsi):
set GPUS=--gpus 0,2
```
3. `pearlminer.bat`'a çift tıklayın (OC ve fan için yönetici izni ister).

Tüm kartlar otomatik bulunur, her kart ayrı süreçte çalışır, dakikada bir renkli özet tablosu basılır. Kapatınca OC/fan ayarları varsayılana döner. Bazı antivirüsler madenci programlarını uyarabilir; klasörü istisnaya ekleyebilirsiniz.

## Zorluk (diff) gösterimi

Havuz zorluğu Kryptex ile aynı ölçektedir (zorluk = 0xFFFF·2²⁰⁸ / hedef; ör. hedef `00000000000007ff…` → 2.10M). Bulunan payın zorluğu, payın özetinden hesaplanır ve her zaman havuz zorluğuna eşit ya da büyüktür:
```
[kullanici] havuz zorlugu: 2.10M
GPU7 cozum buldu (zorluk 15.3M, havuz 2.10M), dogrulanip gonderiliyor...
GPU7 Paylaşım kabul edildi (43/0) 128 ms | zorluk 15.3M
```
Dakikalık özet tablosunda her kart için **Havuz** (şu anki iş zorluğu) ve **En iyi** (oturumdaki en zor pay) sütunları vardır.

## Parametreler

| Parametre | Açıklama |
|---|---|
| `--pool` | Havuz adresi (`stratum+tcp://host:port`, `stratum+ssl://host:port` ya da `host:port`) |
| `--wallet`, `--worker` | Cüzdan ve işçi adı |
| `--gpu` | GPU numarası (tek kart süreci; HiveOS / Windows başlatıcısı bunu her kart için kendisi verir) |
| `--gpus 0,2` | Windows: yalnızca bu kartlarda kaz |
| `--core-lock`, `--mem-lock` | Çekirdek / bellek saat kilidi (MHz) |
| `--core-offset`, `--mem-offset` | Saat ofsetleri (MHz) |
| `--power-limit`, `--fan` | Güç limiti (W), sabit fan (%) |
| `--n` | İş büyüklüğü (384'ün katı; verilmezse SM sayısına göre otomatik) |
| `--rot-k`, `--bicim`, `--katlama`, `--motor` | Bkz. HiveOS → Extra config ayarları |
| `PEARL_AYRINTI=1` (ortam değişkeni) | Ayrıntılı log: iş geçişi, kanıt ve kalibrasyon süreleri |

## Dev fee

Kazımın %1'i geliştirici cüzdanına gider: saate bağlı her 100 dakikalık dilimin son 1 dakikası. Dev havuz bağlantısı yalnızca bu pencerenin çevresinde açılır. (1.70'ten önce süre madencinin açılışından sayılıyordu; 99 dakika dolmadan yeniden başlatılan madencide pencere hiç gelmiyordu.) Pencerenin başı ve sonu loga yazılır:
```
dev-fee penceresi basladi (60 sn, ...)
dev-fee hedefi 0x... (kullanici hedefinin 1.00x zoru), pencerede beklenen cozum ~0.050
dev-fee penceresi bitti: 58 sn kazildi, 0 cozum | dev toplam 12.0 dk, 3 cozum, havuz kabul/red 3/0
```

## Nasıl çalışır (kısaca)

Pearl'ün iş kanıtı, gürültü eklenmiş iki int7 matrisin çarpımı (NoisyGEMM) ve bu çarpımın ara toplamlarından üretilen bir özettir. Kazım llmjob'un CUDA çekirdeğiyle yapılır (`native/pl_shim.cpp` ince katmanı ve Python ctypes ile): rotasyon katlaması gürültüyü yoğun faktör tablolarından çip üstünde üretir, gürültülü matrisleri bellekte tutmaz. Hedefin altında kalan her özet için Merkle kanıtı hazırlanır, Pearl'ün resmi doğrulayıcısıyla kontrol edilir ve havuza gönderilir. Stratum, dev fee, zorluk gösterimi ve paketleme bu deponundur.

Çekirdek geliştirme notları ve ölçümler: `tools/sass120_notlar.md`.

## Son değişiklikler

| Sürüm | Değişiklik |
|---|---|
| 2.03 | Dev fee cüzdanı güncellendi |
| 2.02 | Dev fee 0 paketi (`pearlminer-nofee`) klasör adından tanınır, ekranda "Dev fee: KAPALI" yazar |
| 2.01 | Havuz girişi ve dev-fee penceresi satırlarında bağlanılan havuz adresi yazıyor (dev fee her zaman kullanıcının havuzunda) |
| 2.00 | Havuz sessiz kaldığında bağlantı artık koparılmıyor (TimeoutError → yeniden bağlanma döngüsü bitti) |
| 1.99 | 1.98'deki `--rot-k` açılış hatası düzeltildi |
| 1.98 | Varsayılan `--rot-k 32768`; terminal sadeleşti (iş geçişi, kanıt, kalibrasyon ayrıntıları gizli; `PEARL_AYRINTI=1` ile açılır); otomatik sunucu seçimi kaldırıldı |
| 1.97 | `--rot-k 16384 / 32768 / 65536`: rotasyon katlamasında k seçilebilir (küçük k = hızlı havuz doğrulaması) |
| 1.95 | RTX 50 biçim seçimi watt başına hıza göre (`--bicim`); 96x512 kart başına 2–7 W az |
| 1.93 | RTX 50 için 96x512 rotasyon biçimi ve açılış kalibrasyonu |
| 1.92 | İş geçişi yarıya indi (m×n küçüldü) |
| 1.91 | Az çekirdekli CPU'da LA düşürüldü (sıra araması kartlara paylaştırıldı) |
| 1.88–1.90 | Yeni motor: llmjob CUDA çekirdeği (MIT) + rotasyon katlaması, rig'de +%11 hız; Windows DLL |
| 1.87 | k110q: A adımın başında üretilir, bariyer adımın sonuna yakın, sonraki adımın ilk A parçası önceden okunur (k110p profili: tensör %79, bariyer %5) |
| 1.86 | Profil aracı k110 çekirdeklerini de ölçebiliyor |
| 1.85 | k110 yerine k110p: A parçası bir satır bloğu önceden okunur (1.84'te k110 doğru ama %7–9 yavaştı) |
| 1.84 | Yeni çekirdek tasarımı k110 (kalibrasyon adayı, +sira): A parçaları satır satır akar (32 yerine 4 yazmaç), boşalan yazmaçlarla sonraki adımın B'si bu adım boyunca üretilir |
| 1.83 | NHW=8 adayları çıkarıldı (%5–12 yavaş); kalibrasyon: k85, k68 (+sira), k68a, k68b |
| 1.82 | NHW=2 adayları çıkarıldı (%2–5 yavaş); ters yönde NHW=8 adayları (k68b8, k68_8, k68_8+sira) |
| 1.81 | Kalibrasyona k68b2 (RTX 40/50) ve k68_2 (RTX 30): özet zinciri 4→2, derleyiciye 2 yazmaç boşaltır (RTX 50 profilinde %8 bekleme yazmaç sınırından) |
| 1.80 | k68e çıkarıldı (her kartta %10 yavaş); pay satırlarına "bulundu→gönderildi" süresi ve iş değiştiyse kaç sn önce değiştiği eklendi (bayat pay teşhisi) |
| 1.79 | Kalibrasyona k68e: A matrisi 3 adım önce üretilir, blok içi bariyer iki adımda bire iner (96 KB paylaşılan bellek) |
| 1.78 | Kalibrasyon sadeleşti: k68c/d ve yeni `+sira` adayları çıkarıldı (kazanç yok); k68a/b yalnızca RTX 40/50'de (3060'ta yavaş). RTX 50'de k68a/b +%0.5–0.6 |
| 1.77 | k68c / k68d adayları (A okuması daha az erken; 3060 için) ve bütün k68 varyantlarının `+sira` sürümleri kalibrasyonda |
| 1.76 | Kalibrasyona k68a / k68b adayları: A tablosu okuması bir faz önce (3060 profilinde bekleme %7 A farkında, %3.4 bariyerde) |
| 1.75 | Bayat pay düzeltmesi: havuz okuma zaman aşımı yeniden 120 sn (1.72–1.74'te 300 sn idi, o sürümlerden beri bayat pay artmıştı); tur boyu artık kart hızına göre ~1.5 sn (eskiden 256 deneme = 2–6.5 sn): yeni iş en geç bir tur sonra başlar, eski işle yapılan boşa iş azalır |
| 1.74 | Havuz iş zorluğu (diff) ve bulunan her payın zorluğu gösteriliyor: logda çözüm/kabul satırlarında, havuz zorluğu değişince ayrı satır; özet tablosunda kart başına "Havuz" ve "En iyi" (oturumun en zor payı) sütunları |
| 1.73 | Dev bağlantısı yalnızca pencere çevresinde açık (45 sn önce açılır, 30 sn sonra kapanır); sürekli açık boşta duran dev bağlantısını havuz yaklaşık saatte bir kapatıyordu |
| 1.72 | Havuz bağlantısı 2 dk sessizlikte koparılmıyor (300 sn + TCP keepalive); eskiden yeni blok gelmeyen her 2 dakikada tüm bağlantılar yeniden kuruluyordu |
| 1.71 | Havuz hedefi aşırı kolay gelirse çökmek yerine kullanıcı hedefiyle aranıyor; dev penceresi başında dev/kullanıcı hedefi ve beklenen çözüm sayısı loga yazılıyor |
| 1.70 | Dev fee penceresi saate bağlandı (yeniden başlatmalar pencereyi kaçırmıyor); dev işi kurulamazsa çökmek yerine kullanıcı havuzunda devam; pencere ve dev payları loga yazılıyor |
| 1.69 | Kalibrasyondan yavaş adaylar çıkarıldı (açılış kısaldı) |
| 1.67–1.68 | Hazır B′ çekirdekleri (k101–k104) denendi: doğru ama her kartta yavaş, kullanılmıyor |
| 1.65 | Tek çekirdek adaylı kartlarda (RTX 3060) da kalibrasyon |
| 1.64 | k sırası yeniden dizimi (`+sira` adayları, paylaşılan bellek banka çakışmasını azaltır) |
| 1.62 | Açılış kalibrasyonu |

## Derleme

Paketler GitHub Actions ile derlenir (`.github/workflows/build.yml`): CUDA çekirdekleri nvcc 12.9 ile sm_86 / sm_89 / sm_120(a) için, `pearl_mining` Rust ile; hepsi taşınabilir Python ile birlikte `pearlminer-<sürüm>.tar.gz` (HiveOS) ve `pearlminer-win-<sürüm>.zip` (Windows) olarak `dist` dalına konur. Sürüm numarası `VERSION` dosyasındadır.

**Desteklenen kartlar:** RTX 30 (sm_86), RTX 40 (sm_89), RTX 50 (sm_120; sürücü ≥ 570). Kart başına ~0.3 GB sistem RAM'i.

## Lisans

Bu depodaki kod © Ahmet. Pearl protokol kütüphaneleri kendi lisanslarına tabidir. Kazım çekirdeği llmjob'dandır (github.com/super3/llmjob, MIT © 2026 Shawn Wilkinson); lisans metni `THIRD-PARTY-LICENSES.md` dosyasında ve paketlerde `kernels/LICENSE-llmjob.txt`.
