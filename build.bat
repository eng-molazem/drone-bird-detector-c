@echo off
rem Build drone_monitor.exe with the 64-bit MinGW (TDM-GCC) that ships with Dev-C++.
rem Needs the 64-bit compiler because onnxruntime.dll is 64-bit.
setlocal
set GCC=D:\Program Files (x86)\Dev-Cpp\MinGW64\bin\gcc.exe
set ORT_DIR=%LOCALAPPDATA%\Programs\Python\Python313\Lib\site-packages\onnxruntime\capi

if not exist bin mkdir bin
"%GCC%" -O2 -std=gnu99 -Wall -Wno-unused-function drone_monitor.c -o bin\drone_monitor.exe -lpthread -lm -lmfplat -lmf -lmfuuid -lole32 -luuid -lgdi32 -luser32
if errorlevel 1 exit /b 1

rem onnxruntime is loaded at run time from the folder of the exe
copy /Y "%ORT_DIR%\onnxruntime.dll" bin\ >nul
copy /Y "%ORT_DIR%\onnxruntime_providers_shared.dll" bin\ >nul
echo Built bin\drone_monitor.exe
