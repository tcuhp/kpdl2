# 🥔 PotatoScan v2 — Nhận diện bệnh lá khoai tây

Full-stack app với FastAPI + React, tích hợp model CNN phân loại 3 nhãn bệnh.

## 🗂 Cấu trúc thư mục

```
potato-disease-app/
├── backend/
│   ├── main.py                      ← FastAPI server
│   ├── requirements.txt
│   └── potato_disease_model.keras   ← đặt model vào đây
└── frontend/
    ├── src/
    │   ├── App.jsx                  ← root + navigation
    │   ├── main.jsx
    │   ├── index.css                ← all styles
    │   └── pages/
    │       ├── ScanPage.jsx         ← upload + camera + kết quả
    │       └── DiseasePage.jsx      ← thư viện bệnh
    ├── index.html
    ├── package.json
    └── vite.config.js
```

## 🚀 Cài đặt và chạy

### Bước 1 — Backend

```bash
cd backend

# Virtual environment (khuyến nghị)
python -m venv venv
source venv/bin/activate      # Linux/macOS
# venv\Scripts\activate       # Windows

pip install -r requirements.txt

# Đặt model vào thư mục backend/
cp /đường/dẫn/potato_disease_model.keras .

python main.py
# → API: http://localhost:8000
# → Swagger docs: http://localhost:8000/docs
```

### Bước 2 — Frontend (terminal mới)

```bash
cd frontend
npm install
npm run dev
# → http://localhost:3000
```

## 🌐 API Endpoints

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| GET | `/health` | Kiểm tra trạng thái model |
| GET | `/diseases` | Toàn bộ thông tin bệnh |
| GET | `/diseases/{name}` | Chi tiết một loại bệnh |
| POST | `/predict` | Dự đoán từ ảnh upload |

### Ví dụ gọi predict:
```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@leaf.jpg"
```

## ✨ Tính năng

- **Upload ảnh** — drag & drop hoặc chọn file
- **Chụp ảnh từ camera** — hỗ trợ flip camera trước/sau
- **Kết quả trực quan** — confidence bar, severity badge, biện pháp xử lý
- **Thư viện bệnh** — thông tin chi tiết 3 loại: triệu chứng, điều kiện, điều trị, phòng ngừa

## ⚙️ Tuỳ chỉnh

Nếu thứ tự class trong model khác, sửa dòng này trong `backend/main.py`:
```python
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]
```

Để deploy production, cập nhật CORS origins trong `main.py`:
```python
allow_origins=["https://your-domain.com"]
```
