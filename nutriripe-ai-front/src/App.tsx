// src/App.tsx
import { useState } from "react";
import Header from "./components/Header";
import ImageUpload from "./components/ImageUpload";
import ResultsView from "./components/ResultsView";

interface RipenessSummary {
  raw: number;
  semiRipe: number;
  ripe: number;
  total: number;
  rawRatio: number;
  semiRipeRatio: number;
  ripeRatio: number;
  overall: string;
  verdict: string;
}

interface ScanResult {
  imageUrl: string | null;
  summary: RipenessSummary;
}

const API_BASE = "http://127.0.0.1:5000";

export default function App() {
  const [result, setResult] = useState<ScanResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function analyzeImage(file: File) {
    setLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append("image", file);

    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        throw new Error(`Server error: ${res.status}`);
      }

      const data = await res.json();

      if (!data.summary) {
        throw new Error("Invalid backend response");
      }

      setResult({
        imageUrl: data.imageUrl ? `${API_BASE}${data.imageUrl}` : null,
        summary: data.summary,
      });
    } catch (err: any) {
      setError(err.message || "Unknown error");
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <Header />
      <ImageUpload onAnalyze={analyzeImage} loading={loading} />

      {loading && <p>Analyzing image…</p>}

      {error && <p style={{ color: "red" }}>{error}</p>}

      {result && (
        <ResultsView
          imageUrl={result.imageUrl}
          summary={result.summary}
        />
      )}
    </>
  );
}
