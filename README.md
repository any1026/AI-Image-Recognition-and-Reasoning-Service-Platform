# AI Image Recognition and Inference Service Platform

这是一个对应简历项目“AI 图像识别训练与推理服务平台”的完整工程化实现，覆盖数据集整理、训练/验证划分、YOLOv8 训练评估、ONNX 导出、FastAPI 推理接口、Streamlit 控制台、Docker 部署和 pytest 验证。

## 功能

- 数据集管理：创建数据集、上传图片和 YOLO 标签、扫描缺失标签。
- 数据预处理：自动生成训练集/验证集目录、`manifest.csv` 和 YOLO `data.yaml`。
- 训练实验：支持 dry-run 快速演示，也支持安装 Ultralytics 后进行真实 YOLOv8 训练、评估和 ONNX 导出。
- 推理服务：上传图片后返回类别、置信度、检测框坐标、耗时和可视化结果图。
- 可视化控制台：Streamlit 管理数据集、训练实验和推理。
- 工程交付：SQLite 元数据、Docker Compose、接口文档、端到端冒烟脚本、单元测试。

## 目录结构

```text
backend/app/          FastAPI、服务层、SQLite 元数据
frontend/             Streamlit 控制台
scripts/              演示数据与端到端冒烟流程
deploy/               Dockerfile 和 docker-compose
docs/                 API 与业务流程文档
tests/                pytest 测试
data/                 本地运行数据，已被 .gitignore 忽略
```

## 快速启动

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

打开接口文档：

```text
http://localhost:8000/docs
```

启动 Streamlit 控制台：

```powershell
streamlit run frontend/streamlit_app.py
```

## 一键跑通本地演示

```powershell
python scripts/run_smoke_pipeline.py
```

该脚本会生成一个小型形状检测数据集，完成导入、扫描、划分、dry-run 训练和推理可视化。

## 真实 YOLOv8 训练

安装训练依赖：

```powershell
pip install -r requirements-train.txt
```

创建训练实验时将 `dry_run` 设置为 `false`。平台会调用 Ultralytics YOLOv8，根据 `data/processed/{dataset_id}/data.yaml` 训练、验证并导出 ONNX。

## Docker

```powershell
docker compose -f deploy/docker-compose.yml up --build
```

- API: `http://localhost:8000`
- Streamlit: `http://localhost:8501`

## 测试

```powershell
pytest
```

## 备注

`data/` 和 `OPERATION_LOG_LOCAL.md` 是本地运行/检查文件，不会推送到 GitHub。
