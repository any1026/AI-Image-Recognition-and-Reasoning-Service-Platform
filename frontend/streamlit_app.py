from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st


API_BASE_URL = os.getenv("AIIR_API_BASE_URL", "http://localhost:8000")


st.set_page_config(page_title="AI Recognition Platform", layout="wide")
st.title("AI 图像识别训练与推理平台")

with st.sidebar:
    st.caption("API")
    api_base_url = st.text_input("Base URL", value=API_BASE_URL)


def api_url(path: str) -> str:
    return f"{api_base_url.rstrip('/')}{path}"


tab_dataset, tab_training, tab_inference = st.tabs(["数据集", "训练实验", "推理"])

with tab_dataset:
    st.subheader("创建数据集")
    with st.form("create_dataset"):
        name = st.text_input("数据集名称", value="demo-detection")
        classes = st.text_input("类别列表", value="object")
        train_ratio = st.slider("训练集比例", min_value=0.5, max_value=0.95, value=0.8, step=0.05)
        submitted = st.form_submit_button("创建")
        if submitted:
            payload = {
                "name": name,
                "task_type": "detection",
                "classes": [item.strip() for item in classes.split(",") if item.strip()],
                "train_ratio": train_ratio,
            }
            response = requests.post(api_url("/api/datasets"), json=payload, timeout=30)
            st.json(response.json())

    response = requests.get(api_url("/api/datasets"), timeout=30)
    datasets = response.json() if response.ok else []
    dataset_ids = [item["id"] for item in datasets]
    selected_dataset = st.selectbox("选择数据集", dataset_ids, format_func=lambda item: next(d["name"] for d in datasets if d["id"] == item) if item else "")
    uploaded_images = st.file_uploader("上传图片", type=["jpg", "jpeg", "png", "bmp", "webp"], accept_multiple_files=True)
    uploaded_labels = st.file_uploader("上传 YOLO 标签", type=["txt"], accept_multiple_files=True)
    if st.button("上传并扫描", disabled=not selected_dataset or not uploaded_images):
        files = [("images", (file.name, file.getvalue(), file.type or "application/octet-stream")) for file in uploaded_images]
        label_files = [("labels", (file.name, file.getvalue(), "text/plain")) for file in uploaded_labels]
        upload_response = requests.post(api_url(f"/api/datasets/{selected_dataset}/files"), files=files + label_files, timeout=120)
        st.json(upload_response.json())
        scan_response = requests.post(api_url(f"/api/datasets/{selected_dataset}/scan"), timeout=30)
        st.json(scan_response.json())

    if st.button("划分训练/验证集", disabled=not selected_dataset):
        split_response = requests.post(api_url(f"/api/datasets/{selected_dataset}/split"), timeout=60)
        st.json(split_response.json())

with tab_training:
    st.subheader("训练实验")
    response = requests.get(api_url("/api/datasets"), timeout=30)
    datasets = response.json() if response.ok else []
    dataset_ids = [item["id"] for item in datasets]
    dataset_id = st.selectbox("数据集", dataset_ids, key="train_dataset")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        experiment_name = st.text_input("实验名称", value="yolov8n-baseline")
        model_size = st.selectbox("YOLOv8 模型", ["n", "s", "m", "l", "x"])
    with col_b:
        epochs = st.number_input("Epochs", min_value=1, max_value=500, value=10)
        image_size = st.number_input("图片尺寸", min_value=64, max_value=1536, value=640, step=32)
    with col_c:
        batch_size = st.number_input("Batch", min_value=1, max_value=128, value=8)
        dry_run = st.toggle("Dry run", value=True)

    if st.button("启动训练", disabled=not dataset_id):
        payload = {
            "dataset_id": dataset_id,
            "name": experiment_name,
            "model_type": "yolov8",
            "model_size": model_size,
            "epochs": int(epochs),
            "image_size": int(image_size),
            "batch_size": int(batch_size),
            "device": "cpu",
            "dry_run": dry_run,
        }
        train_response = requests.post(api_url("/api/experiments"), json=payload, timeout=30)
        st.json(train_response.json())

    experiments = requests.get(api_url("/api/experiments"), timeout=30).json()
    st.dataframe(experiments, use_container_width=True)

with tab_inference:
    st.subheader("上传图片推理")
    experiments = requests.get(api_url("/api/experiments"), timeout=30).json()
    completed = [item for item in experiments if item["status"] == "completed"]
    experiment_ids = [item["id"] for item in completed]
    experiment_id = st.selectbox("实验", experiment_ids, format_func=lambda item: next(e["name"] for e in completed if e["id"] == item) if item else "")
    image = st.file_uploader("推理图片", type=["jpg", "jpeg", "png", "bmp", "webp"], key="infer_image")
    confidence = st.slider("置信度阈值", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
    if st.button("开始推理", disabled=not experiment_id or image is None):
        files = {"image": (image.name, image.getvalue(), image.type or "application/octet-stream")}
        result = requests.post(
            api_url(f"/api/experiments/{experiment_id}/infer"),
            params={"confidence_threshold": confidence},
            files=files,
            timeout=60,
        )
        payload = result.json()
        st.json(payload)
        visual = payload.get("visualization_path")
        if visual and Path(visual).exists():
            st.image(visual, caption="可视化结果")
