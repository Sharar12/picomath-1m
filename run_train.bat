@echo off
rem Usage: run_train.bat --stage stage1 [--steps N] ...
call "%~dp0set_env.bat"
"%PY%" "%PROJ%run_train.py" %*
