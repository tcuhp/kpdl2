from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import tensorflow as tf
import numpy as np
from PIL import Image
import io, time, base64

app = FastAPI(
    title="Leaf Disease Check API",
    description="Nhận diện bệnh lá khoai tây bằng CNN",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Cấu hình ─────────────────────────────────────────────────────────────────
MODEL_PATH = "./potato_disease_model.keras"
IMAGE_SIZE = (256, 256)
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

DISEASE_DB = {
    "Early Blight": {
        "vi_name": "Bệnh Đốm Vòng",
        "pathogen": "Alternaria solani (nấm)",
        "severity": "medium",
        "color": "#F59E0B",
        "icon": "🍂",
        "description": (
            "Bệnh đốm vòng là bệnh nấm phổ biến trên khoai tây, "
            "gây ra bởi nấm Alternaria solani. Bệnh xuất hiện trước tiên "
            "trên lá già phía dưới, tạo ra các đốm nâu tối hình tròn hoặc "
            "bầu dục với các vòng đồng tâm đặc trưng (giống mắt bò), "
            "thường có quầng vàng xung quanh."
        ),
        "symptoms": [
            "Đốm nâu tối, hình tròn, đường kính 3–15mm",
            "Vòng đồng tâm rõ ràng bên trong đốm (như mắt bò)",
            "Quầng vàng xung quanh vết bệnh",
            "Lá già bị nhiễm trước, lan dần lên lá non",
            "Mô lá bị chết khô khi bệnh nặng",
        ],
        "conditions": [
            "Nhiệt độ 24–29°C và độ ẩm cao (>90%)",
            "Mưa thường xuyên xen kẽ nắng",
            "Cây thiếu dinh dưỡng, đặc biệt thiếu đạm",
            "Vết thương cơ học tạo điểm xâm nhập",
        ],
        "treatments": [
            "Phun thuốc chứa chlorothalonil, mancozeb hoặc azoxystrobin",
            "Loại bỏ ngay lá và cành bị nhiễm bệnh, tiêu hủy đúng cách",
            "Bón phân cân đối, bổ sung đạm đầy đủ",
            "Tưới nước gốc, tránh để nước đọng trên lá",
            "Phun phòng định kỳ mỗi 7–10 ngày trong mùa ẩm",
        ],
        "prevention": [
            "Luân canh cây trồng 2–3 năm, không trồng họ Solanaceae liên tiếp",
            "Dùng giống kháng bệnh (Atlantic, Kennebec)",
            "Thoát nước tốt, không để đất quá ẩm",
            "Vệ sinh đồng ruộng sau thu hoạch",
        ],
        "economic_impact": "Có thể gây mất 20–30% năng suất nếu không kiểm soát kịp thời.",
    },
    "Late Blight": {
        "vi_name": "Bệnh Mốc Sương",
        "pathogen": "Phytophthora infestans (nấm noãn)",
        "severity": "high",
        "color": "#EF4444",
        "icon": "💀",
        "description": (
            "Bệnh mốc sương là bệnh nguy hiểm nhất trên khoai tây, "
            "gây ra bởi Phytophthora infestans. Đây là nguyên nhân trực tiếp "
            "của nạn đói khoai tây Ireland (1845–1849) làm hơn 1 triệu người "
            "chết đói. Bệnh lan nhanh trong điều kiện mát và ẩm, có thể phá "
            "hủy toàn bộ ruộng khoai tây chỉ trong vài ngày."
        ),
        "symptoms": [
            "Vết bệnh nước, xanh tối, bất định hình ở mép lá",
            "Mặt dưới lá có lớp mốc trắng xám (bào tử nấm)",
            "Vết bệnh nhanh chuyển nâu rồi đen, mô lá chết",
            "Thân và cuống lá cũng bị nhiễm, có vết thâm đen",
            "Củ khoai tây bị thối nâu từ bên ngoài vào",
        ],
        "conditions": [
            "Nhiệt độ mát 10–25°C, lý tưởng 15–18°C",
            "Độ ẩm không khí >90%, sương mù, mưa phùn",
            "Bộ lá ướt liên tục >10–12 giờ",
            "Vùng thung lũng, đất thấp, ít thông gió",
        ],
        "treatments": [
            "Phun thuốc metalaxyl, cymoxanil, hoặc mandipropamid NGAY khi phát hiện",
            "Nhổ bỏ và tiêu hủy (đốt/chôn sâu) toàn bộ cây bệnh nặng",
            "Phun phòng 5–7 ngày/lần khi thời tiết thuận lợi cho bệnh",
            "Kết hợp thuốc tiếp xúc và thuốc nội hấp để tăng hiệu quả",
            "Dừng tưới phun mưa, chuyển sang tưới nhỏ giọt",
        ],
        "prevention": [
            "Trồng giống kháng bệnh (Sarpo Mira, Defender)",
            "Phun thuốc đồng (Bordeaux mixture) phòng ngừa định kỳ",
            "Không trồng mật độ quá dày, đảm bảo thông thoáng",
            "Phá hủy tàn dư cây trồng triệt để sau mùa vụ",
            "Theo dõi dự báo bệnh (BlightWatch, SIMCAST)",
        ],
        "economic_impact": "Bệnh có thể gây mất 100% vụ mùa nếu không phát hiện và xử lý kịp thời.",
    },
    "Healthy": {
        "vi_name": "Cây Khỏe Mạnh",
        "pathogen": "Không có mầm bệnh",
        "severity": "none",
        "color": "#22C55E",
        "icon": "🌿",
        "description": (
            "Lá khoai tây không có dấu hiệu bệnh tật. "
            "Màu xanh đều, phiến lá căng, gân lá rõ ràng. "
            "Tiếp tục duy trì chế độ chăm sóc tốt và theo dõi "
            "định kỳ để phát hiện sớm các dấu hiệu bệnh."
        ),
        "symptoms": [
            "Lá màu xanh đều, tươi sáng",
            "Phiến lá căng và bóng, không có đốm",
            "Gân lá rõ ràng, không bị biến dạng",
            "Không có vết thối, héo, hoặc đổi màu",
        ],
        "conditions": [
            "Đất thoát nước tốt, pH 5.8–6.5",
            "Tưới đều đặn, không để hạn hán hay úng nước",
            "Bón phân NPK cân đối theo giai đoạn sinh trưởng",
        ],
        "treatments": [
            "Tiếp tục chế độ chăm sóc hiện tại",
            "Bón thúc NPK 15-15-15 theo định kỳ",
            "Duy trì độ ẩm đất 60–70%",
            "Kiểm tra sâu bệnh 1 tuần/lần",
        ],
        "prevention": [
            "Theo dõi thường xuyên, đặc biệt trong mùa mưa",
            "Bổ sung vi lượng canxi, magiê để tăng sức đề kháng",
            "Phun phòng sinh học (Trichoderma) định kỳ",
            "Ghi chép nhật ký chăm sóc để theo dõi xu hướng",
        ],
        "economic_impact": "Cây khỏe mạnh cho năng suất tối ưu 25–35 tấn/ha.",
    },
}

# ── Load model ────────────────────────────────────────────────────────────────
print("🔄 Loading model...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"✅ Model ready — input {model.input_shape}, output {model.output_shape}")
except Exception as e:
    print(f"❌ Model load failed: {e}")
    model = None

# ── Helpers ───────────────────────────────────────────────────────────────────
def preprocess(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMAGE_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, 0)

# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"service": "PotatoScan API v2", "status": "running"}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "classes": CLASS_NAMES}

@app.get("/diseases")
def get_all_diseases():
    """Trả về thông tin chi tiết tất cả loại bệnh — dùng cho trang Disease Info."""
    return {"diseases": DISEASE_DB}

@app.get("/diseases/{disease_name}")
def get_disease(disease_name: str):
    """Trả về thông tin chi tiết một loại bệnh cụ thể."""
    if disease_name not in DISEASE_DB:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy bệnh: {disease_name}")
    return DISEASE_DB[disease_name]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Nhận ảnh lá khoai tây, trả về kết quả phân loại bệnh."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Chỉ chấp nhận file ảnh (JPEG/PNG/WEBP)")
    if model is None:
        raise HTTPException(status_code=503, detail="Model chưa sẵn sàng")

    t0 = time.time()
    image_bytes = await file.read()

    try:
        arr = preprocess(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Lỗi đọc ảnh: {e}")

    preds = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    label = CLASS_NAMES[idx]
    elapsed_ms = round((time.time() - t0) * 1000, 1)

    all_preds = sorted(
        [{"class": CLASS_NAMES[i], "confidence": round(float(preds[i]) * 100, 2),
          "color": DISEASE_DB[CLASS_NAMES[i]]["color"]} for i in range(len(CLASS_NAMES))],
        key=lambda x: x["confidence"], reverse=True
    )

    return JSONResponse({
        "prediction": label,
        "confidence": round(float(preds[idx]) * 100, 2),
        "disease_info": DISEASE_DB[label],
        "all_predictions": all_preds,
        "inference_time_ms": elapsed_ms,
        "filename": file.filename,
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
