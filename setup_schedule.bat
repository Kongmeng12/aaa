@echo off
:: ============================================================
:: setup_schedule.bat
:: ສ້າງ Windows Task Scheduler task ສຳລັບ archive.py
:: Run as Administrator
:: ============================================================

:: --- ປ່ຽນ path ຕາມ environment ຂອງທ່ານ ---
set PROJECT_DIR=d:\Aproject\aaa
set PYTHON_EXE=%PROJECT_DIR%\venv\Scripts\python.exe
set SCRIPT=%PROJECT_DIR%\archive.py
set TASK_NAME=OdienMall_Archive

:: --- ກວດ path ---
if not exist "%PYTHON_EXE%" (
    echo ERROR: ບໍ່ພົບ Python: %PYTHON_EXE%
    echo ກວດ path venv ໃຫ້ຖືກຕ້ອງ
    pause
    exit /b 1
)

:: --- ລຶບ task ເກົ່າ (ຖ້າມີ) ---
schtasks /delete /tn "%TASK_NAME%" /f >nul 2>&1

:: --- ສ້າງ task ໃໝ່ ---
:: ທຳງານທຸກວັນທີ 1 ຂອງເດືອນ ຕອນ 02:00
schtasks /create ^
  /tn "%TASK_NAME%" ^
  /tr "\"%PYTHON_EXE%\" \"%SCRIPT%\" --days 90" ^
  /sc MONTHLY ^
  /d 1 ^
  /st 02:00 ^
  /ru SYSTEM ^
  /rl HIGHEST ^
  /f

if %errorlevel% == 0 (
    echo.
    echo ✓ Task "%TASK_NAME%" ສ້າງສຳເລັດ
    echo   - ທຳງານ: ທຸກວັນທີ 1 ຂອງເດືອນ ຕອນ 02:00
    echo   - Script: %SCRIPT%
    echo   - Python: %PYTHON_EXE%
    echo.
    echo ທົດລອງ run ດຽວນີ້:
    echo   schtasks /run /tn "%TASK_NAME%"
    echo.
    echo ເບິ່ງ log:
    echo   type "%PROJECT_DIR%\archives\archive.log"
) else (
    echo ERROR: ສ້າງ task ບໍ່ສຳເລັດ — ລອງ Run as Administrator
)

pause
