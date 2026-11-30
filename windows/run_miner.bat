@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
net session >nul 2>&1
if errorlevel 1 (
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b
)
rem ===== AYARLAR =====
rem Havuz: stratum+tcp://adres:port  (SSL icin stratum+ssl://adres:port)
set POOL=stratum+tcp://prl.kryptex.network:7048
set WALLET=prl1p89rwr37f04p897jkf66csx2x8mh9ed64gkye6dall3m4suy8h9aszgr7dq
set WORKER=PC
rem OC: cekirdek kilidi / bellek kilidi / cekirdek ofset / fan
set OC=--core-lock 1625 --mem-lock 810 --core-offset 195 --fan 99
rem ===================
:dongu
.\.venv\Scripts\python pearl_miner.py --pool %POOL% --wallet %WALLET% --worker %WORKER% %OC% %*
echo Madenci durdu/coktu, 10 sn sonra yeniden baslatiliyor... (cikmak icin Ctrl+C)
timeout /t 10 /nobreak >nul
goto dongu
