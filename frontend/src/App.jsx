import { useState } from "react";
import ScanPage from "./pages/ScanPage";
import DiseasePage from "./pages/DiseasePage";
import "./index.css";

export default function App() {
  const [tab, setTab] = useState("scan");

  return (
    <div className="app-root">
      <div className="grain" />
      <div className="glow-top" />
      <div className="glow-bottom" />

      <nav className="navbar">
        <div className="nav-brand">
          <span className="nav-potato">🍃</span>
          <span className="nav-title">Leaf Disease check</span>
        </div>
        <div className="nav-tabs">
          <button
            className={`nav-tab ${tab === "scan" ? "active" : ""}`}
            onClick={() => setTab("scan")}
          >
            <span>🔬</span> Quét bệnh
          </button>
          <button
            className={`nav-tab ${tab === "diseases" ? "active" : ""}`}
            onClick={() => setTab("diseases")}
          >
            <span>📖</span> Thư viện bệnh
          </button>
        </div>
        <div className="nav-status">
          <span className="status-dot" />
          API online
        </div>
      </nav>

      <main className="main-content">
        {tab === "scan" ? <ScanPage /> : <DiseasePage />}
      </main>
    </div>
  );
}
