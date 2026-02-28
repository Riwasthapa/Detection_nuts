import { useEffect, useState } from "react";
import ImageUpload from "../components/ImageUpload";
import AnalysisDisplay from "../components/AnalysisDisplay";
import { checkHealth, analyzeImage } from "../services/api";
import { ScanResult } from "../types";

export default function Home() {
  const [backendOk, setBackendOk] = useState(false);
  const [result, setResult] = useState<ScanResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    checkHealth()
      .then(() => setBackendOk(true))
      .catch(() => setBackendOk(false));
  }, []);

  async function handleAnalyze(file: File) {
    setLoading(true);
    setError(null);

    try {
      const data = await analyzeImage(file);
      setResult(data);
    } catch {
      setError("Failed to analyze image");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <h1>Upload Your Image to Detect Nuts</h1>

      <p className={backendOk ? "status-ok" : "status-bad"}>
        Backend: {backendOk ? "CONNECTED" : "DISCONNECTED"}
      </p>

      <ImageUpload onAnalyze={handleAnalyze} loading={loading} />

      {error && <p className="error">{error}</p>}

      {result && <AnalysisDisplay result={result} />}
    </div>
  );
}
