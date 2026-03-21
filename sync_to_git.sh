#!/bin/bash
set -e

#========================================
# 配置区 - 请修改为你自己的 GitHub 仓库地址
#========================================
MY_REMOTE_NAME="my"
MY_REMOTE_URL="git@github.com/gogoduan/CodeplotCoT-R1.git"
BRANCH_NAME="main"

#========================================
# 代理配置
#========================================
setup_proxy() {
    export HTTP_PROXY=http://127.0.0.1:16375
    export http_proxy=http://127.0.0.1:16375
    export HTTPS_PROXY=http://127.0.0.1:16375
    export https_proxy=http://127.0.0.1:16375
    echo "[INFO] 已设置代理: $HTTP_PROXY"
}

check_network() {
    if curl -s --connect-timeout 5 https://github.com > /dev/null 2>&1; then
        echo "[INFO] 网络正常，无需代理"
        return 0
    else
        echo "[WARN] 无法直接访问 GitHub，尝试设置代理..."
        setup_proxy
        if curl -s --connect-timeout 5 https://github.com > /dev/null 2>&1; then
            echo "[INFO] 代理设置成功，网络已恢复"
            return 0
        else
            echo "[ERROR] 设置代理后仍无法访问 GitHub"
            return 1
        fi
    fi
}

#========================================
# 更新 .gitignore，排除大文件和数据目录
#========================================
update_gitignore() {
    local IGNORE_FILE=".gitignore"
    local MARKER="# === Custom: exclude large files and data ==="

    if grep -q "$MARKER" "$IGNORE_FILE" 2>/dev/null; then
        echo "[INFO] .gitignore 已包含大文件排除规则，跳过"
        return
    fi

    cat >> "$IGNORE_FILE" << 'GITIGNORE_EOF'

# === Custom: exclude large files and data ===
*.parquet
*.tar
*.tar.gz
*.tar.bz2
*.tar.xz
*.zip
*.pt
*.pth
*.bin
*.safetensors
*.ckpt
*.jsonl
*.json.gz
*.arrow
*.h5
*.hdf5
*.onnx
*.npy
*.npz
*.log
sync_to_git.sh
nohup.out

# 数据和模型目录
Draft_data/
Math-VR-RL/
multimodal-open-r1-8k-verified/
ori_data/
grpo-Qwen2.5-VL-3B-Instruct/
trainer_output/
=0.46.1
=4.56.1

# 图片
*.png
*.jpg
*.jpeg
*.bmp
*.gif
GITIGNORE_EOF

    echo "[INFO] 已更新 .gitignore，排除大文件和数据目录"
}

#========================================
# 主流程
#========================================
cd "$(dirname "$0")"
echo "============================================"
echo "  Git 代码同步脚本"
echo "============================================"
echo "[INFO] 工作目录: $(pwd)"

# 1. 检查网络 & 设置代理
check_network || { echo "[ERROR] 网络不可用，退出"; exit 1; }

# 2. 更新 .gitignore
update_gitignore

# 3. 设置远程仓库
if [ -z "$MY_REMOTE_URL" ]; then
    echo ""
    echo "[WARN] 你的 origin 指向 huggingface/trl 官方仓库，无法直接 push。"
    echo "       请先在 GitHub 上创建你自己的仓库，然后修改本脚本顶部的 MY_REMOTE_URL。"
    echo ""
    echo "       或者手动执行:"
    echo "         git remote add my https://github.com/YOUR_USERNAME/YOUR_REPO.git"
    echo ""
    read -p "请输入你的 GitHub 仓库 URL (留空跳过 push): " MY_REMOTE_URL
    if [ -z "$MY_REMOTE_URL" ]; then
        echo "[INFO] 未提供仓库 URL，将只执行 commit 不 push"
    fi
fi

if [ -n "$MY_REMOTE_URL" ]; then
    if git remote get-url "$MY_REMOTE_NAME" > /dev/null 2>&1; then
        CURRENT_URL=$(git remote get-url "$MY_REMOTE_NAME")
        if [ "$CURRENT_URL" != "$MY_REMOTE_URL" ]; then
            git remote set-url "$MY_REMOTE_NAME" "$MY_REMOTE_URL"
            echo "[INFO] 已更新远程仓库 '$MY_REMOTE_NAME' -> $MY_REMOTE_URL"
        else
            echo "[INFO] 远程仓库 '$MY_REMOTE_NAME' 已存在: $MY_REMOTE_URL"
        fi
    else
        git remote add "$MY_REMOTE_NAME" "$MY_REMOTE_URL"
        echo "[INFO] 已添加远程仓库 '$MY_REMOTE_NAME' -> $MY_REMOTE_URL"
    fi
fi

# 4. 查看将要提交的文件（排除大文件后）
echo ""
echo "[INFO] 以下文件将被添加/提交:"
echo "--- 修改的已跟踪文件 ---"
git diff --name-only
echo "--- 新的未跟踪文件 ---"
git ls-files --others --exclude-standard
echo ""

# 5. 添加并提交
git add -A
STAGED=$(git diff --cached --name-only)
if [ -z "$STAGED" ]; then
    echo "[INFO] 没有需要提交的更改"
    exit 0
fi

echo "[INFO] 暂存文件列表:"
git diff --cached --stat

COMMIT_MSG="sync: update code files $(date '+%Y-%m-%d %H:%M:%S')"
git commit -m "$COMMIT_MSG"
echo "[INFO] 已提交: $COMMIT_MSG"

# 6. Push
if [ -n "$MY_REMOTE_URL" ]; then
    echo "[INFO] 正在推送到 $MY_REMOTE_NAME/$BRANCH_NAME ..."
    git push -u "$MY_REMOTE_NAME" HEAD:"$BRANCH_NAME" --force
    echo "[INFO] 推送成功!"
else
    echo "[INFO] 已完成本地 commit，未配置远程仓库，跳过 push。"
    echo "       稍后可手动执行: git push <remote> HEAD:main"
fi

echo ""
echo "============================================"
echo "  同步完成!"
echo "============================================"
