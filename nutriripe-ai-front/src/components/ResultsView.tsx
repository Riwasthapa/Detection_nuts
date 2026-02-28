// Results: single result image (nuts without background) + aggregated ratios + verdict only.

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

interface Props {
  imageUrl: string | null;
  summary: RipenessSummary;
}

export default function ResultsView({ imageUrl, summary }: Props) {
  const { total, raw, semiRipe, ripe, rawRatio, semiRipeRatio, ripeRatio, overall, verdict } = summary;

  if (total === 0) {
    return (
      <section className="results">
        <h3>Detection Results</h3>
        <p className="no-nuts">No nuts detected in the image.</p>
      </section>
    );
  }

  const rawPct = (rawRatio * 100).toFixed(1);
  const semiPct = (semiRipeRatio * 100).toFixed(1);
  const ripePct = (ripeRatio * 100).toFixed(1);

  return (
    <section className="results">
      <h3>Detection Results</h3>

      {imageUrl && (
        <div className="result-image-wrap">
          <img src={imageUrl} alt="Detected nuts (background removed)" className="result-image" />
        </div>
      )}

      <div className="results-verdict">
        <span className={`verdict-badge ${verdict.toLowerCase().replace(/\s/g, "-")}`}>
          {verdict}
        </span>
      </div>

      <div className="results-summary">
        <h4 className="overall-ripeness">{overall}</h4>
        <p className="summary-total">
          <strong>{total}</strong> nut{total !== 1 ? "s" : ""} detected
        </p>
        <div className="summary-ratios">
          <div className="ratio-row">
            <span className="ratio-label raw">Raw</span>
            <span className="ratio-value">{raw} ({rawPct}%)</span>
          </div>
          <div className="ratio-row">
            <span className="ratio-label semi-ripe">Semi-ripe</span>
            <span className="ratio-value">{semiRipe} ({semiPct}%)</span>
          </div>
          <div className="ratio-row">
            <span className="ratio-label ripe">Ripe</span>
            <span className="ratio-value">{ripe} ({ripePct}%)</span>
          </div>
        </div>
      </div>
    </section>
  );
}
