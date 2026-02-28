// src/utils/summarizeScan.js

export function summarizeScan(results) {
  const summary = {
    total: results.length,
    counts: {
      unripe: 0,
      ripe: 0,
      overripe: 0
    },
    confidenceSum: {
      unripe: 0,
      ripe: 0,
      overripe: 0
    }
  };

  results.forEach(r => {
    summary.counts[r.label]++;
    summary.confidenceSum[r.label] += r.confidence;
  });

  const avgConfidence = {};
  Object.keys(summary.counts).forEach(label => {
    avgConfidence[label] =
      summary.counts[label] === 0
        ? 0
        : summary.confidenceSum[label] / summary.counts[label];
  });

  const score = {};
  Object.keys(summary.counts).forEach(label => {
    score[label] = summary.counts[label] * avgConfidence[label];
  });

  const finalLabel = Object.keys(score).reduce((a, b) =>
    score[a] > score[b] ? a : b
  );

  return {
    total: summary.total,
    counts: summary.counts,
    avgConfidence,
    final: {
      label: finalLabel,
      confidence: avgConfidence[finalLabel]
    }
  };
}

// 👇 THIS is where ML becomes advice, not numbers
export function verdictMessage(label, confidence) {
  const pct = Math.round(confidence * 100);

  if (label === "unripe")
    return `Most nuts are unripe (${pct}% confidence). Harvesting now is not recommended.`;

  if (label === "ripe")
    return `Nuts appear ripe (${pct}% confidence). This is a good time to harvest.`;

  return `Many nuts are overripe (${pct}% confidence). Quality may be reduced.`;
}
