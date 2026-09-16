# 基础镜像必须用 3.11，与本机开发环境（Python 3.11.16）保持一致。
# 原来写的 3.10 会导致 requirements.txt 装不上 —— 那份文件是从 3.11 环境冻结出来的，
# 其中 numpy 2.4.6 / pandas 3.0.5 / scipy 1.17.1 / scikit-learn 1.9.0 / onnxruntime 1.29.0
# 都只发布了 cp311+ 的 wheel，3.10 上只能去编译源码，构建必然失败（实测核对过每个包的 wheel 列表）。
FROM python:3.11-slim

# 设置工作目录
WORKDIR /app

# torch 的纯 Python 依赖先从国内 PyPI 镜像装好。
# 为什么不能一步搞定：--index-url 会把 PyPI **整个替换掉**，pip 只看得到 PyTorch 那一个索引；
# 而该索引上的 typing-extensions 只提供源码包（.tar.gz），构建源码包又需要 flit_core，
# 它不在 PyTorch 索引上 —— 于是整步以 "No matching distribution found for flit_core" 失败（实测）。
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
    filelock typing-extensions sympy networkx jinja2 fsspec

# 再装 CPU 版 torch：依赖已满足，这一步只下载 torch/torchvision 本体，不会去构建任何源码包
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 安装系统级依赖（为了编译 jieba、pymupdf 以及 FlagEmbedding 的底层依赖）
# OpenGL 运行库：用 libgl1，不要用 libgl1-mesa-glx。
# 后者在 Debian trixie（当前 python:3.10-slim 的基础镜像）里只有个空壳名字，
# 装的时候直接报 "Package 'libgl1-mesa-glx' has no installation candidate"（实测，exit 100）。
# 注意 apt-cache show 会显示它「存在」，判断能不能装必须看 apt-cache policy 的 Candidate 行。
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    libgl1 \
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