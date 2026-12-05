@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Saat/fan ayarlari icin yonetici yetkisi gerekir
net session >nul 2>&1
if errorlevel 1 (
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b
)
title Pearl Madenci

:dongu
rem =================== AYARLAR ===================
rem Havuz: stratum+tcp://adres:port   (SSL icin stratum+ssl://adres:port)
set POOL=stratum+tcp://prl.kryptex.network:7048
rem Cuzdan adresiniz
set WALLET=prl1...CUZDAN_ADRESINIZ
rem Isci (rig) adi
set WORKER=%COMPUTERNAME%
rem OC (istege bagli, tum kartlara uygulanir). Bos birakilirsa dokunulmaz.
rem   ornek: set OC=--core-lock 1650 --mem-lock 810 --core-offset 195 --fan 90
set OC=
rem Yalnizca bazi kartlar: ornek  set GPUS=--gpus 0,2   (bos = hepsi)
set GPUS=
rem ===============================================
echo.
echo Kullanilan ayarlar: havuz=%POOL%  isci=%WORKER%  OC=[%OC%]  %GPUS%
echo (Ayari degistirince bir sonraki yeniden baslatmada gecerli olur; hemen icin pencereyi kapatip bati tekrar acin)
echo.
pearlminer.exe %GPUS% --pool %POOL% --wallet %WALLET% --worker %WORKER% %OC% %*
echo Madenci kapandi, 10 sn sonra yeniden baslatiliyor... (cikmak icin pencereyi kapatin)
timeout /t 10 /nobreak >nul
goto dongu
