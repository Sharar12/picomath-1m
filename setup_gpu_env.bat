@echo off
rem Creates .venv INSIDE this project (D: drive) reusing the system CUDA torch
rem install; pip/HF/torch caches all stay under .\.cache in this folder.
call "%~dp0set_env.bat"
if exist "%PROJ%.venv\Scripts\python.exe" (
  echo venv already exists: %PROJ%.venv
) else (
  python -m venv --system-site-packages "%PROJ%.venv"
)
"%PY%" -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
echo.
echo Optional baselines deps (downloaded into .\.cache\pip inside this folder):
echo   .venv\Scripts\pip install transformers huggingface_hub
