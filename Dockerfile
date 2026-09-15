# 使用轻量级 Python 镜像
FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 手动安装 CPU 版 torch
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 安装系统级依赖（为了编译 jieba、pymupdf 以及 FlagEmbedding 的底层依赖）
# 注意：安装 libgl1-mesa-glx 是为了避免某些图像/PDF处理库报错
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# 先复制 requirements.txt 并安装依赖（利用 Docker 缓存）
COPY requirements.txt .
# 使用清华源加速安装，顺便限制 torch 为 CPU 版（因为服务器/本地无GPU，这样能大幅减小镜像体积）
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 复制项目所有代码
COPY . .

# 强制开启 HuggingFace 离线模式，防止在容器内联网下载模型
ENV HF_HUB_OFFLINE=1
ENV HF_ENDPOINT=https://hf-mirror.com

# 暴露 Streamlit 端口
EXPOSE 8501

# 启动命令
# --server.fileWatcherType none 极其重要！关闭 Streamlit 文件监视器，防止之前遇到的 torchvision 导入报错
# --server.address 0.0.0.0 允许外部网络访问
CMD ["streamlit", "run", "src/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.fileWatcherType", "none"]