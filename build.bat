@echo off
rem Usage: build.bat [target]
setlocal
set "VSBT=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
if not defined VSCMD_VER call "%VSBT%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=%VSBT%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VSBT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cd /d "%~dp0"
if not exist build\build.ninja cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 1
if "%~1"=="" (cmake --build build -j 12) else (cmake --build build -j 12 --target %*)
