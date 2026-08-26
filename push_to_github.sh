#!/bin/bash
# GitHub推送脚本 - 当网络恢复时使用

echo "🚀 开始推送到GitHub..."
echo "📂 项目目录: $(pwd)"
echo "⏰ 开始时间: $(date)"

# 切换到项目目录
cd "$(dirname "$0")"

# 检查Git状态
echo "📊 检查Git状态..."
git status

# 显示待推送提交
echo "📝 待推送提交:"
git log origin/main..HEAD --oneline

# 尝试推送
echo "🔄 正在推送到GitHub..."
if git push origin main; then
    echo "✅ 推送成功！"
    echo "⏰ 完成时间: $(date)"

    # 显示最新提交记录
    echo "📋 最新提交记录:"
    git log --oneline -3

    exit 0
else
    echo "❌ 推送失败，请检查网络连接"
    echo "💡 提示: 可以尝试以下解决方案:"
    echo "   1. 检查网络连接"
    echo "   2. 切换网络环境(如使用手机热点)"
    echo "   3. 检查防火墙设置"
    echo "   4. 稍后重新运行此脚本"
    exit 1
fi