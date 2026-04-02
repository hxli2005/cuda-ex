@echo off
setlocal

REM ============================================================================
REM run.bat
REM 作用：一键完成“初始化 VS C++ 编译环境 -> nvcc 编译 -> 运行程序”。
REM 适用：Windows + CUDA Toolkit + Visual Studio Build Tools (C++ workload)
REM 用法：在当前目录直接执行：run.bat
REM ============================================================================

REM [1/4] 优先使用本机固定路径
set "VCVARS=D:\vs\VC\Auxiliary\Build\vcvars64.bat"

REM [2/4] 若固定路径不存在，则使用 vswhere 自动查找 VS 安装目录
if not exist "%VCVARS%" (
    if exist "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" (
        for /f "usebackq delims=" %%i in (`"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
            set "VSROOT=%%i"
        )
        if defined VSROOT set "VCVARS=%VSROOT%\VC\Auxiliary\Build\vcvars64.bat"
    )
)

REM 找不到 vcvars64.bat 说明 C++ 工具链不可用，直接退出。
if not exist "%VCVARS%" (
    echo [ERROR] Cannot find vcvars64.bat. Please install Visual Studio Build Tools with C++ workload.
    exit /b 1
)

REM [3/4] 注入 MSVC 编译环境（cl/link 等工具会被加入 PATH）
call "%VCVARS%" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Failed to initialize MSVC environment.
    exit /b 1
)

REM [4/4] 编译 CUDA 程序
REM -O3            : 更激进优化
REM --use_fast_math: 使用更快的近似数学实现（可能略降精度）
REM -arch=sm_89    : Ada 架构（如 RTX 4070 Ti）
REM -lcublas       : 链接 cuBLAS 库
nvcc matmul_minimal.cu -O3 --use_fast_math -arch=sm_89 -lcublas -o matmul_minimal.exe
if errorlevel 1 (
    echo [ERROR] Build failed.
    exit /b 1
)

REM 编译成功后立即运行，可在控制台查看校验/计时/CSV 输出提示。
echo.
echo [OK] Build succeeded. Running...
matmul_minimal.exe
