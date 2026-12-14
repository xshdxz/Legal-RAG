"""从 legal_docs/ 全量重建本地 Chroma 向量库。

用法：
    python scripts/rebuild_db.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.db_utils import rebuild_database  # noqa: E402

if __name__ == "__main__":
    rebuild_database()
