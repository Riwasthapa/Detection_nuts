export interface ScanResult {
  ripeness_label: "unripe" | "ripe" | "overripe";
  confidence: number;
  image_url: string;
  detections: {
    class: string;
    confidence: number;
  }[];
}
