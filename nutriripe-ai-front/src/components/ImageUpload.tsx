interface Props {
  onAnalyze: (file: File) => void;
  loading: boolean;
}

export default function ImageUpload({ onAnalyze, loading }: Props) {
  return (
    <div className="upload-card">
      <h3>Upload Image</h3>

      <input
        type="file"
        accept="image/*"
        onChange={(e) => {
          if (e.target.files?.[0]) {
            onAnalyze(e.target.files[0]);
          }
        }}
      />

      <button disabled={loading}>
        {loading ? "Analyzing..." : "Analyze Image"}
      </button>
    </div>
  );
}
