// src/utils/summarizeScan.ts

export type NutResult = {
  label: "unripe" | "ripe" | "overripe";
  confidence: number;
};

export type ScanSummary = {
  total: number;
  counts: Record<string, number>;
  final: {
    label: string;
    confidence: number;
  };
};

export function summarizeScan(results: NutResult[]): ScanSummary {
  const counts = {
    unripe: 0,
    ripe: 0,
    overripe: 0
  };

  const confidenceSum = {
    unripe: 0,
    ripe: 0,
    overripe: 0
  };

  results.forEach(r => {
    counts[r.label]++;
    confidenceSum[r.label] += r.confidence;
  });

  const scores: Record<string, number> = {};

  (Object.keys(counts) as Array<keyof typeof counts>).forEach(label => {
    const avg =
      counts[label] === 0 ? 0 : confidenceSum[label] / counts[label];
    scores[label] = counts[label] * avg;
  });

  const finalLabel = Object.keys(scores).reduce((a, b) =>
    scores[a] > scores[b] ? a : b
  );

  return {
    total: results.length,
    counts,
    final: {
      label: finalLabel,
      confidence:
        counts[finalLabel as keyof typeof counts] === 0
          ? 0
          : confidenceSum[finalLabel as keyof typeof counts] /
            counts[finalLabel as keyof typeof counts]
    }
  };
}

export function verdictMessage(label: string, confidence: number): string {
  const pct = Math.round(confidence * 100);

  switch (label) {
    case "unripe":
      return `Most nuts are unripe (${pct}% confidence). Harvesting now is not recommended.`;
    case "ripe":
      return `Nuts appear ripe (${pct}% confidence). This is a good time to harvest.`;
    case "overripe":
      return `Many nuts are overripe (${pct}% confidence). Quality may be reduced.`;
    default:
      return "Unable to determine ripeness confidently.";
  }
}
