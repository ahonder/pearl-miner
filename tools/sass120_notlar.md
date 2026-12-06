# RTX 50 (sm_120) el SASS denemeleri - olcum sonuclari (6 Aralik 2026, rig, k=16384)

| Test (1.55-1.59) | 5070 Ti TMAC/s | Sonuc |
|---|---|---|
| k85 uretim (ptxas) | 180.3 | referans, %89.9 |
| cubin aynen (nvcc -cubin yolu) | 180.2 | ayni |
| 1 IMMA NOP yapildi | 183.3 HAYIR | surucu .text SASS'ini calistiriyor (capmerc'ten yeniden uretmiyor) |
| IMMA araligi 16 -> 8 | 178.6 EVET | donanim tensor hattini kendisi kisiyor; aralik dogruluk icin gerekmez |
| .nv.capmerc sifirlandi | 180.2 EVET | capmerc kullanilmiyor |
| R253/R254 kullanimi (siralamasiz) | illegal instruction | ptxas her cekirdekte maxR+2 yazmaci ayiriyor (REG = maxR+3); kullanilamaz. R1 de yigin isaretcisi, dokunma |
| k85sched: hash dallari kosullu komut + IMMA araliklari dolu (statik 1067 -> 774 dongu) | 171.2 EVET | %5 YAVAS |
| ayni, yeniden adlandirmasiz | 169.1 EVET | |
| 15 kosullu hash komutunun onune atlama dali | 172.1 EVET | %4.5 YAVAS (LDSM gecikmesini o komutlar ortuyordu; dal + bekleme) |

Mikro olcum (1.59, blok/SM 1, warp/SMSP 2, ptxas siralamasi), tensor tepesinin yuzdesi:

| MMA basina ek komut | 5070 Ti | 5060 Ti | 3060 |
|---|---|---|---|
| 0 | 100.1 | 100.1 | 99.5 |
| 1 LOP3 | 97.3 | 97.4 | 98.7 |
| 2 LOP3 | 94.0 | 94.0 | 94.5 |
| 4 LOP3 | 83.3 | 83.3 | 88.8 |
| 2 ADD | 96.8 | 96.9 | 97.5 |
| 1 / 2 / 4 DP4A | 97.2 / 94.6 / 90.0 | 97.3 / 94.7 / 90.1 | 98.6 / 94.8 / 82.8 |

Cikarimlar:
- MMA disi komutlar IMMA golgesinde bedava degil: 3 kaynakli LOP3 ~0.45-0.8, ADD ~0.25 tensor dongusu.
- k85'te warp basina tur basina ~83 MMA disi komut (MMA basina ~1.7) -> %90. ptxas siralamasi bu yapi icin yerel en iyi;
  yer degistirme / kosullu komut / dal ekleme hep yavaslatti.
- SRB rigde her kart tipinde tensor tavaninin ~%99.7'sinde: MMA basina neredeyse hic ek komut yok demek.
  Bu yapida (her adimda tablolardan LDSM + dif ile A'/B' uretimi, adres hesabi) bu mumkun degil; kazanc ancak
  farkli bir yapiyla gelir (ornegin A'/B' int8'i is/nonce basina onceden uretip saf GEMM boru hatti: cp.async + ldmatrix + IMMA + hash).
- 64 bit XOR sm_120'de tek komut degil (iki LOP3); hash 0.5 LOP3/MMA'nin altina inmiyor.
