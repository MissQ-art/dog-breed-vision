@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动真实犬种图像模式识别网页（ResNet18 迁移学习）...
".venv\Scripts\python.exe" web_app.py
pause
