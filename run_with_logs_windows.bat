@echo on
setlocal EnableExtensions EnableDelayedExpansion

REM ================================================================
REM  One-Click Installer/Runner WITH LOGGING (for either project)
REM  Usage: Put this .bat inside the project folder (where app.py is)
REM         then double-click to run.
REM  It will:
REM    - Detect Python (py/python)
REM    - Create/activate .venv
REM    - Install requirements (fallback to minimal deps)
REM    - Try ports 8501..8505
REM    - Start Streamlit and log to run_log.txt
REM ================================================================

cd /d "%~dp0"

if not exist "app.py" (
  echo [HATA] app.py bu klasorde bulunamadi. Lutfen .bat dosyasini projenin icine kopyalayin.
  pause
  exit /b 1
)

REM --- Detect Python ---
where py >nul 2>nul
if %errorlevel%==0 (
  set "PYEXE=py"
) else (
  where python >nul 2>nul
  if %errorlevel%==0 (
    set "PYEXE=python"
  ) else (
    echo [HATA] Python bulunamadi. https://www.python.org/downloads/
    pause
    exit /b 1
  )
)

REM --- Create venv if missing ---
if not exist ".venv" (
  echo [INFO] Sanal ortam (.venv) olusturuluyor...
  "%PYEXE%" -m venv ".venv"
  if errorlevel 1 (
    echo [HATA] Sanal ortam olusturulamadi.
    pause
    exit /b 1
  )
)

REM --- Activate venv ---
call ".venv\Scripts\activate.bat"
if errorlevel 1 (
  echo [HATA] Sanal ortam etkinlestirilemedi.
  pause
  exit /b 1
)

REM --- Upgrade base tools ---
echo [INFO] pip/setuptools/wheel guncelleniyor...
python -m pip install --upgrade pip wheel setuptools

REM --- Install requirements or minimal fallback ---
set "PIP_OK=1"
if exist "requirements.txt" (
  echo [INFO] requirements.txt yukleniyor...
  pip install -r requirements.txt
  if errorlevel 1 (
    set "PIP_OK=0"
  )
) else (
  set "PIP_OK=0"
)

if "%PIP_OK%"=="0" (
  echo [UYARI] requirements kurulumu basarisiz veya dosya yok. Minimal paketler yukleniyor...
  pip install streamlit pandas numpy plotly
)

REM --- Pick a free port (8501..8505) ---
set "PORT=8501"
for %%P in (8501 8502 8503 8504 8505) do (
  powershell -NoProfile -Command "(New-Object Net.Sockets.TcpClient).Connect('127.0.0.1',%%P)" >nul 2>&1
  if errorlevel 1 (
    set "PORT=%%P"
    goto :FOUNDPORT
  )
)
:FOUNDPORT
echo [INFO] Kullanilacak port: %PORT%

REM --- Start Streamlit with logging (PowerShell Tee to file) ---
echo [INFO] Uygulama baslatiliyor... (log: run_log.txt)
echo URL: http://localhost:%PORT%

powershell -NoProfile -ExecutionPolicy Bypass -Command "python -m streamlit run 'app.py' --server.port %PORT% 2>&1 | Tee-Object -FilePath 'run_log.txt'"

echo.
echo [INFO] Uygulama kapandi veya sonlandi. Son 40 satir log:
echo ------------------------------------------------------------
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-Content -Tail 40 'run_log.txt'"
echo ------------------------------------------------------------
pause
