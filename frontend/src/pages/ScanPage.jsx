import { useState, useRef, useCallback, useEffect } from "react";

const API = "http://localhost:8000";

const SEV = {
  high:   { label: "Nguy hiểm cao", bg: "#3D1515", text: "#FCA5A5", dot: "#EF4444" },
  medium: { label: "Trung bình",    bg: "#3D2E00", text: "#FDE68A", dot: "#F59E0B" },
  none:   { label: "Khỏe mạnh",    bg: "#0D3320", text: "#86EFAC", dot: "#22C55E" },
};

export default function ScanPage() {
  const [mode, setMode] = useState("upload"); // "upload" | "camera"
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [drag, setDrag] = useState(false);
  const [camReady, setCamReady] = useState(false);
  const [camError, setCamError] = useState(null);
  const [facingMode, setFacingMode] = useState("environment");

  const fileRef = useRef(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);

  // ── Camera ────────────────────────────────────────────────────────────────
  const startCamera = useCallback(async () => {
    setCamError(null);
    setCamReady(false);
    try {
      if (streamRef.current) streamRef.current.getTracks().forEach(t => t.stop());
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } }
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => setCamReady(true);
      }
    } catch (err) {
      setCamError("Không thể truy cập camera: " + err.message);
    }
  }, [facingMode]);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop());
      streamRef.current = null;
    }
    setCamReady(false);
  }, []);

  useEffect(() => {
    if (mode === "camera") startCamera();
    else stopCamera();
    return () => stopCamera();
  }, [mode, facingMode]);

  const capturePhoto = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      const f = new File([blob], "camera-capture.jpg", { type: "image/jpeg" });
      setFile(f);
      setPreview(URL.createObjectURL(blob));
      setResult(null);
      setError(null);
      setMode("upload"); // switch to show preview + analyze
      stopCamera();
    }, "image/jpeg", 0.92);
  };

  // ── Upload ────────────────────────────────────────────────────────────────
  const handleFile = (f) => {
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
    setError(null);
  };

  const reset = () => {
    setFile(null); setPreview(null); setResult(null); setError(null);
  };

  // ── Predict ───────────────────────────────────────────────────────────────
  const predict = async () => {
    if (!file) return;
    setLoading(true); setError(null); setResult(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch(`${API}/predict`, { method: "POST", body: fd });
      if (!res.ok) throw new Error((await res.json()).detail || "Server error");
      setResult(await res.json());
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const sev = result ? SEV[result.disease_info.severity] : null;

  return (
    <div className="scan-root">
      {/* ── Mode switcher ── */}
      <div className="mode-switcher">
        <button
          className={`mode-btn ${mode === "upload" ? "mode-active" : ""}`}
          onClick={() => { setMode("upload"); reset(); }}
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>
          </svg>
          Upload ảnh
        </button>
        <button
          className={`mode-btn ${mode === "camera" ? "mode-active" : ""}`}
          onClick={() => { setMode("camera"); reset(); }}
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
            <circle cx="12" cy="13" r="4"/>
          </svg>
          Chụp ảnh
        </button>
      </div>

      <div className="scan-grid">
        {/* ── Left: input panel ── */}
        <div className="card">
          {mode === "camera" ? (
            <div className="camera-wrap">
              <div className="camera-viewfinder">
                <video ref={videoRef} autoPlay playsInline muted className="camera-video" />
                <canvas ref={canvasRef} style={{ display: "none" }} />
                {!camReady && !camError && (
                  <div className="cam-overlay">
                    <div className="cam-spinner" />
                    <span>Đang khởi động camera...</span>
                  </div>
                )}
                {camError && (
                  <div className="cam-overlay cam-error-overlay">
                    <span style={{ fontSize: 36 }}>📵</span>
                    <p>{camError}</p>
                  </div>
                )}
                {camReady && (
                  <>
                    <div className="cam-corner tl" /><div className="cam-corner tr" />
                    <div className="cam-corner bl" /><div className="cam-corner br" />
                  </>
                )}
              </div>
              <div className="cam-controls">
                <button
                  className="cam-flip"
                  onClick={() => setFacingMode(f => f === "environment" ? "user" : "environment")}
                  title="Lật camera"
                >
                  🔄
                </button>
                <button className="cam-shutter" onClick={capturePhoto} disabled={!camReady}>
                  <span className="shutter-ring" />
                </button>
                <div style={{ width: 44 }} />
              </div>
              <p className="cam-hint">Hướng camera vào lá khoai tây, đảm bảo đủ sáng</p>
            </div>
          ) : (
            <>
              <div
                className={`dropzone ${drag ? "dz-active" : ""} ${preview ? "dz-filled" : ""}`}
                onClick={() => !preview && fileRef.current?.click()}
                onDragOver={e => { e.preventDefault(); setDrag(true); }}
                onDragLeave={() => setDrag(false)}
                onDrop={e => { e.preventDefault(); setDrag(false); handleFile(e.dataTransfer.files[0]); }}
              >
                {preview ? (
                  <div className="preview-wrap">
                    <img src={preview} alt="preview" className="preview-img" />
                    <button className="preview-remove" onClick={e => { e.stopPropagation(); reset(); }}>✕</button>
                    <div className="preview-footer">{file?.name}</div>
                  </div>
                ) : (
                  <div className="dz-empty">
                    <div className="dz-icon">
                      <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" opacity=".5">
                        <rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/>
                        <polyline points="21 15 16 10 5 21"/>
                      </svg>
                    </div>
                    <p className="dz-main">Kéo thả ảnh vào đây</p>
                    <p className="dz-sub">JPEG · PNG · WEBP</p>
                    <button className="dz-browse" onClick={e => { e.stopPropagation(); fileRef.current?.click(); }}>
                      Chọn từ máy tính
                    </button>
                  </div>
                )}
              </div>
              <input ref={fileRef} type="file" accept="image/*" style={{ display: "none" }}
                onChange={e => handleFile(e.target.files[0])} />
            </>
          )}

          {mode === "upload" && (
            <button
              className={`analyze-btn ${(!file || loading) ? "analyze-disabled" : ""}`}
              onClick={predict}
              disabled={!file || loading}
            >
              {loading
                ? <><span className="btn-spinner" /> Đang phân tích...</>
                : <><span>🔬</span> Phân tích bệnh</>}
            </button>
          )}

          {error && <div className="error-msg">⚠️ {error}</div>}
        </div>

        {/* ── Right: results panel ── */}
        <div className="card result-card">
          {!result && !loading && (
            <div className="result-empty">
              <div style={{ fontSize: 64, marginBottom: 16 }}>🌱</div>
              <p>Tải ảnh lên và nhấn<br /><strong>Phân tích bệnh</strong> để xem kết quả</p>
            </div>
          )}

          {loading && (
            <div className="result-empty">
              <div className="analyze-anim">🔬</div>
              <p style={{ marginTop: 16 }}>Mô hình đang xử lý...</p>
            </div>
          )}

          {result && (
            <div className="result-body">
              {/* Hero */}
              <div className="result-hero" style={{ borderColor: result.disease_info.color }}>
                <div className="hero-icon">{result.disease_info.icon}</div>
                <div className="hero-info">
                  <div className="hero-en">{result.prediction}</div>
                  <div className="hero-vi">{result.disease_info.vi_name}</div>
                  <div className="hero-pathogen">{result.disease_info.pathogen}</div>
                </div>
                <div className="hero-conf" style={{ color: result.disease_info.color }}>
                  <span className="conf-num">{result.confidence}%</span>
                  <span className="conf-lbl">confidence</span>
                </div>
              </div>

              {/* Severity */}
              <div className="sev-tag" style={{ background: sev.bg, color: sev.text }}>
                <span className="sev-dot" style={{ background: sev.dot }} />
                {sev.label}
                {result.disease_info.severity !== "none" && (
                  <span style={{ marginLeft: "auto", fontSize: 11, opacity: 0.7 }}>
                    {result.disease_info.economic_impact}
                  </span>
                )}
              </div>

              {/* Confidence bars */}
              <div className="section">
                <div className="section-label">Xác suất phân loại</div>
                {result.all_predictions.map(p => (
                  <div key={p.class} className="bar-row">
                    <span className="bar-name">{p.class}</span>
                    <div className="bar-track">
                      <div className="bar-fill" style={{ width: `${p.confidence}%`, background: p.color }} />
                    </div>
                    <span className="bar-val">{p.confidence}%</span>
                  </div>
                ))}
              </div>

              {/* Treatment */}
              <div className="section">
                <div className="section-label">
                  {result.disease_info.severity === "none" ? "💡 Lời khuyên chăm sóc" : "💊 Biện pháp xử lý"}
                </div>
                <ul className="treat-list">
                  {result.disease_info.treatments.slice(0, 4).map((t, i) => (
                    <li key={i} className="treat-item">
                      <span className="treat-dot" style={{ background: result.disease_info.color }} />
                      {t}
                    </li>
                  ))}
                </ul>
              </div>

              <div className="result-meta">
                ⚡ {result.inference_time_ms}ms · {result.filename}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
