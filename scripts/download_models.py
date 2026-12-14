"""下载本地模型：向量模型 bge-small-zh-v1.5 与重排模型 bge-reranker-base。

为什么需要这个脚本：
  models/ 同时在 .gitignore 和 .dockerignore 里（模型太大，不适合进仓库），
  但 config.get_embeddings() 和 retriever.get_reranker() 都是从本地目录加载的，
  新克隆的仓库没有模型就直接启动失败。原仓库没有任何说明或脚本，属于「上手即卡住」。

用法：
    python scripts/download_models.py                 # 默认走 hf-mirror 国内镜像
    HF_ENDPOINT=https://huggingface.co python scripts/download_models.py
"""
from __future__ import annotations

import os

# 必须在 import huggingface_hub 之前设置，否则镜像不生效
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

MODELS = {
    # 本地目录名 : HuggingFace 仓库
    "bge-small-zh-v1.5": "BAAI/bge-small-zh-v1.5",
    "bge-reranker-base": "BAAI/bge-reranker-base",
}
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("缺少依赖 huggingface_hub，请先执行: pip install -r requirements.txt")
        return 1

    print("HF_ENDPOINT = " + os.environ["HF_ENDPOINT"])
    failed = []
    for local_name, repo_id in MODELS.items():
        target = os.path.join(PROJECT_ROOT, "models", local_name)
        if os.path.isdir(target) and os.listdir(target):
            print("[跳过] " + local_name + " 已存在: " + target)
            continue
        print("[下载] " + repo_id + " -> " + target)
        try:
            snapshot_download(
                repo_id=repo_id,
                local_dir=target,
                # 只取推理需要的文件，跳过 onnx / 训练权重等大文件
                ignore_patterns=["*.onnx", "onnx/*", "*.h5", "*.msgpack", "*.ot"],
            )
            print("[完成] " + local_name)
        except Exception as exc:                       # noqa: BLE001
            print("[失败] " + local_name + ": " + str(exc))
            failed.append(local_name)

    if failed:
        print("\n以下模型下载失败，可重试或手动放置到 models/ 目录: " + ", ".join(failed))
        return 1
    print("\n全部模型就绪。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
