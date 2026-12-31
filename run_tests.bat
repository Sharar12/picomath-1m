@echo off
call "%~dp0set_env.bat"
"%PY%" -m unittest discover -s tests -v %*
