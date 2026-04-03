import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "lib"))

from backend.app.main import app

if __name__ == "__main__":
    import uvicorn
    from backend.app.init_data import init_db

    init_db()
    print("\n" + "="*60)
    print("  农田害虫实时识别与预警系统")
    print("  基于深度学习 - FastAPI + YOLOv8")
    print("="*60)
    print("  API 文档: http://127.0.0.1:8000/docs")
    print("  前端页面: http://127.0.0.1:8000/")
    print("="*60 + "\n")

    uvicorn.run(
        "run:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level="info"
    )
