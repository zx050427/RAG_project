@echo off
REM GitHub推送脚本 - Windows版本
REM 当网络恢复时双击运行此文件

echo ========================================
echo 🚀 GitHub 推送脚本
echo ========================================
echo 📂 项目目录: %~dp0
echo ⏰ 开始时间: %date% %time%
echo.

REM 切换到项目目录
cd /d "%~dp0"

echo 📊 检查Git状态...
git status
echo.

echo 📝 待推送提交:
git log origin/main..HEAD --oneline
echo.

echo ========================================
echo 🔄 正在推送到GitHub...
echo ========================================
git push origin main

if %errorlevel% equ 0 (
    echo.
    echo ========================================
    echo ✅ 推送成功！
    echo ========================================
    echo ⏰ 完成时间: %date% %time%
    echo.
    echo 📋 最新提交记录:
    git log --oneline -3
    echo.
    echo 🎉 项目已成功推送到GitHub！
    echo 🌐 访问: https://github.com/zx050427/RAG_project
) else (
    echo.
    echo ========================================
    echo ❌ 推送失败
    echo ========================================
    echo 💡 可能的解决方案:
    echo    1. 检查网络连接
    echo    2. 切换网络环境(如使用手机热点)
    echo    3. 检查防火墙设置
    echo    4. 稍后重新运行此脚本
    echo    5. 尝试使用GitHub Desktop推送
    echo.
)

pause