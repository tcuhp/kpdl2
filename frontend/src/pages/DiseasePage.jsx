import { useState, useEffect } from "react";

const API = "http://localhost:8000";

const DISEASES_FALLBACK = {
  "Early Blight": {
    vi_name: "Bệnh Đốm Vòng", pathogen: "Alternaria solani", severity: "medium",
    color: "#F59E0B", icon: "🍂",
    description: "Bệnh nấm phổ biến gây đốm nâu hình tròn với vòng đồng tâm đặc trưng, thường xuất hiện trên lá già trước.",
    symptoms: ["Đốm nâu tối, hình tròn đường kính 3–15mm","Vòng đồng tâm bên trong đốm","Quầng vàng xung quanh vết bệnh","Lá già bị nhiễm trước"],
    conditions: ["Nhiệt độ 24–29°C, độ ẩm >90%","Mưa xen kẽ nắng","Cây thiếu dinh dưỡng"],
    treatments: ["Phun chlorothalonil hoặc mancozeb","Loại bỏ lá bị nhiễm","Bón phân cân đối đạm","Tưới nước gốc"],
    prevention: ["Luân canh 2–3 năm","Dùng giống kháng bệnh","Vệ sinh đồng ruộng sau thu hoạch"],
    economic_impact: "Gây mất 20–30% năng suất nếu không kiểm soát.",
  },
  "Late Blight": {
    vi_name: "Bệnh Mốc Sương", pathogen: "Phytophthora infestans", severity: "high",
    color: "#EF4444", icon: "💀",
    description: "Bệnh nguy hiểm nhất khoai tây — nguyên nhân nạn đói Ireland 1845. Lan rất nhanh trong điều kiện mát và ẩm.",
    symptoms: ["Vết nước xanh tối ở mép lá","Mốc trắng xám mặt dưới lá","Vết nhanh chuyển nâu đen","Thối củ từ ngoài vào"],
    conditions: ["Nhiệt độ 10–25°C, độ ẩm >90%","Sương mù, mưa phùn liên tục","Bộ lá ướt >10 giờ"],
    treatments: ["Phun metalaxyl hoặc cymoxanil NGAY khi phát hiện","Nhổ bỏ và đốt cây bệnh nặng","Phun phòng 5–7 ngày/lần mùa ẩm"],
    prevention: ["Giống kháng bệnh (Sarpo Mira)","Phun đồng phòng ngừa","Không trồng mật độ dày","Phá hủy tàn dư sau vụ"],
    economic_impact: "Có thể mất 100% vụ mùa nếu không xử lý kịp thời.",
  },
  "Healthy": {
    vi_name: "Cây Khỏe Mạnh", pathogen: "Không có mầm bệnh", severity: "none",
    color: "#22C55E", icon: "🌿",
    description: "Lá xanh đều, khỏe mạnh, không có dấu hiệu bệnh tật. Tiếp tục duy trì chế độ chăm sóc tốt.",
    symptoms: ["Lá màu xanh đều, tươi","Phiến lá căng, không đốm","Gân lá rõ, không biến dạng"],
    conditions: ["Đất pH 5.8–6.5","Tưới đều, không hạn/úng","Bón NPK cân đối"],
    treatments: ["Tiếp tục chế độ hiện tại","Bón thúc NPK định kỳ","Kiểm tra 1 tuần/lần"],
    prevention: ["Theo dõi thường xuyên mùa mưa","Bổ sung canxi, magiê","Phun Trichoderma phòng ngừa"],
    economic_impact: "Cây khỏe cho năng suất 25–35 tấn/ha.",
  },
};

const SEV_CONFIG = {
  high:   { label: "Nguy hiểm cao", bg: "#3D1515", text: "#FCA5A5" },
  medium: { label: "Trung bình",    bg: "#3D2E00", text: "#FDE68A" },
  none:   { label: "Khỏe mạnh",    bg: "#0D3320", text: "#86EFAC" },
};

const TABS = ["Triệu chứng", "Điều kiện", "Điều trị", "Phòng ngừa"];
const TAB_KEYS = ["symptoms", "conditions", "treatments", "prevention"];
const TAB_ICONS = ["🔍", "🌡️", "💊", "🛡️"];

export default function DiseasePage() {
  const [diseases, setDiseases] = useState(DISEASES_FALLBACK);
  const [selected, setSelected] = useState("Late Blight");
  const [activeTab, setActiveTab] = useState(0);

  useEffect(() => {
    fetch(`${API}/diseases`)
      .then(r => r.json())
      .then(d => { if (d.diseases) setDiseases(d.diseases); })
      .catch(() => {}); // fallback to static data
  }, []);

  const d = diseases[selected];
  const sev = SEV_CONFIG[d.severity];

  return (
    <div className="disease-root">
      <div className="disease-header">
        <h2 className="disease-title">📖 Thư viện bệnh khoai tây</h2>
        <p className="disease-subtitle">Thông tin chi tiết về 3 nhãn phân loại của mô hình</p>
      </div>

      {/* Disease cards selector */}
      <div className="disease-selector">
        {Object.entries(diseases).map(([name, info]) => (
          <button
            key={name}
            className={`ds-card ${selected === name ? "ds-active" : ""}`}
            style={{ "--accent": info.color }}
            onClick={() => { setSelected(name); setActiveTab(0); }}
          >
            <span className="ds-icon">{info.icon}</span>
            <div className="ds-names">
              <span className="ds-en">{name}</span>
              <span className="ds-vi">{info.vi_name}</span>
            </div>
            <div className="ds-sev" style={{ background: SEV_CONFIG[info.severity].bg, color: SEV_CONFIG[info.severity].text }}>
              {SEV_CONFIG[info.severity].label}
            </div>
          </button>
        ))}
      </div>

      {/* Detail panel */}
      <div className="disease-detail" style={{ "--accent": d.color }}>
        {/* Hero banner */}
        <div className="dd-hero">
          <div className="dd-hero-icon">{d.icon}</div>
          <div className="dd-hero-text">
            <div className="dd-hero-en">{selected}</div>
            <div className="dd-hero-vi">{d.vi_name}</div>
            <div className="dd-hero-pathogen">
              <span className="pathogen-badge">🦠 {d.pathogen}</span>
              <span className="sev-badge" style={{ background: sev.bg, color: sev.text }}>
                {sev.label}
              </span>
            </div>
          </div>
        </div>

        <p className="dd-desc">{d.description}</p>

        <div className="dd-impact">
          <span style={{ color: d.color }}>📊</span>
          {d.economic_impact}
        </div>

        {/* Tabs */}
        <div className="dd-tabs">
          {TABS.map((t, i) => (
            <button
              key={t}
              className={`dd-tab ${activeTab === i ? "dd-tab-active" : ""}`}
              onClick={() => setActiveTab(i)}
            >
              {TAB_ICONS[i]} {t}
            </button>
          ))}
        </div>

        {/* Tab content */}
        <ul className="dd-list">
          {(d[TAB_KEYS[activeTab]] || []).map((item, i) => (
            <li key={i} className="dd-item">
              <span className="dd-bullet" style={{ background: d.color }} />
              {item}
            </li>
          ))}
        </ul>
      </div>

      <div className="disease-note">
        ⚠️ Thông tin mang tính tham khảo. Hãy tham vấn chuyên gia nông nghiệp để được tư vấn chính xác.
      </div>
    </div>
  );
}
