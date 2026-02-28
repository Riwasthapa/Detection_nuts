import { useEffect, useRef } from "react";

interface Detection {
  bbox: [number, number, number, number]; // x, y, w, h
  confidence: number;
  ripeness: string;
}

interface Props {
  imageUrl: string;
  detections: Detection[];
}

export default function BoundingBoxCanvas({ imageUrl, detections }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);

  const draw = () => {
    const img = imgRef.current;
    const canvas = canvasRef.current;
    if (!img || !canvas) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const displayWidth = img.clientWidth;
    const displayHeight = img.clientHeight;

    canvas.width = displayWidth;
    canvas.height = displayHeight;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const scaleX = displayWidth / img.naturalWidth;
    const scaleY = displayHeight / img.naturalHeight;

    detections.forEach((det) => {
      const [x, y, w, h] = det.bbox;

      ctx.strokeStyle = "lime";
      ctx.lineWidth = 2;
      ctx.strokeRect(
        x * scaleX,
        y * scaleY,
        w * scaleX,
        h * scaleY
      );

      ctx.fillStyle = "lime";
      ctx.font = "14px Arial";
      ctx.fillText(
        det.ripeness,
        x * scaleX,
        Math.max(10, y * scaleY - 5)
      );
    });
  };

  useEffect(() => {
    const img = imgRef.current;
    if (!img) return;

    if (img.complete) {
      // Image already loaded (cache case)
      draw();
    } else {
      img.onload = draw;
    }

    window.addEventListener("resize", draw);
    return () => window.removeEventListener("resize", draw);
  }, [imageUrl, detections]);

  return (
    <div style={{ position: "relative", display: "inline-block" }}>
      <img
        ref={imgRef}
        src={imageUrl}
        alt="result"
        style={{ maxWidth: "100%", display: "block" }}
      />
      <canvas
        ref={canvasRef}
        style={{
          position: "absolute",
          top: 0,
          left: 0,
          pointerEvents: "none",
        }}
      />
    </div>
  );
}
