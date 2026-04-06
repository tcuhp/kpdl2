# 🏋️ Hướng dẫn Train lại Model

## Tại sao model cũ kém?
Model cũ dùng CNN đơn giản tự xây từ đầu, ít tham số, dễ bị nhầm.
Model mới dùng **EfficientNetB0 + Transfer Learning** — đã được train trên 1.2 triệu ảnh (ImageNet).

## Cấu trúc dataset cần có

```
dataset/
├── Early Blight/
│   ├── img001.jpg
│   ├── img002.jpg
│   └── ...
├── Late Blight/
│   └── ...
└── Healthy/
    └── ...
```

> Dataset PlantVillage từ Kaggle thường có tên thư mục dạng:
> `Potato___Early_blight`, `Potato___Late_blight`, `Potato___healthy`
> → Dùng luôn được, không cần đổi tên

## Cách chạy

```bash
# Kích hoạt venv311
cd potato-disease-app
venv311\Scripts\activate    # Windows
# source venv311/bin/activate  # macOS/Linux

# Cài thêm matplotlib (nếu chưa có)
pip install matplotlib

# Chạy train — thay ./dataset bằng đường dẫn dataset của bạn
python train.py --data ./dataset

# Hoặc chỉ định rõ hơn
python train.py --data C:/datasets/PlantVillage/potato --output potato_disease_model_v2.keras
```

## Kết quả sau khi train

- File `potato_disease_model_v2.keras` — model mới
- File `training_history.png` — biểu đồ accuracy/loss
- Thư mục `logs/` — TensorBoard logs

## Dùng model mới với backend

```bash
# Copy model mới vào backend
copy potato_disease_model_v2.keras backend\potato_disease_model.keras

# Chạy lại backend
cd backend
python main.py
```

> Model mới giữ nguyên tên file `potato_disease_model.keras`
> nên không cần sửa code backend.

## Kỳ vọng độ chính xác

| Model | Accuracy |
|-------|----------|
| CNN cũ (đơn giản) | ~70–80% |
| EfficientNetB0 + Transfer Learning | **~95–99%** |

## ⚠️ Lưu ý thứ tự class

Sau khi train xong, terminal sẽ in ra:
```
Class names theo thứ tự: ['Early Blight', 'Late Blight', 'Healthy']
```

Nếu thứ tự **khác** với trên, hãy cập nhật `backend/main.py`:
```python
CLASS_NAMES = ["...", "...", "..."]  # theo đúng thứ tự terminal in ra
```
