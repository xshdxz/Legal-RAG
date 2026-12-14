# 基础镜像必须用 3.11，与本机开发环境（Python 3.11.16）保持一致。
# 原来写的 3.10 会导致 requirements.txt 装不上 —— 那份文件是从 3.11 环境冻结出来的，
# 其中 numpy 2.4.6 / pandas 3.0.5 / scipy 1.17.1 / scikit-learn 1.9.0 / onnxruntime 1.29.0
# 都只发布了 cp311+ 的 wheel，3.10 上只能去编译源码，构建必然失败（实测核对过每个包的 wheel 列表）。
FROM python:3.11-slim

# 设置工作目录
WORKDIR /app

# 安装系统级依赖（为了编译 jieba、pymupdf 以及 FlagEmbedding 的底层依赖）
# OpenGL 运行库：用 libgl1，不要用 libgl1-mesa-glx。
# 后者在 Debian trixie 里只有个空壳名字，装的时候直接报 "has no installation candidate"。
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# 复制并安装全部依赖（requirements.txt 已通过 --extra-index-url 固定 CPU 版 torch）
COPY requirements.txt .
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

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