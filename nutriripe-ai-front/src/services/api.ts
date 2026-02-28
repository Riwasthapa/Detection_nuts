const API_BASE = "http://127.0.0.1:5000";


// export async function checkHealth() {
//   const res = await fetch(`${API_BASE}/`);
//   if (!res.ok) throw new Error("Backend not reachable");
//   return res.json();
// }


// export async function predict(image: File) {
//   const formData = new FormData();
//   formData.append("image", image);

//   const res = await fetch(`${API_BASE}/predict`, {
//     method: "POST",
//     body: formData,
//   });

//   if (!res.ok) {
//     const err = await res.json();
//     throw new Error(err.error || "Prediction failed");
//   }

//   return res.json();
// }

export async function checkHealth(): Promise<boolean> {
  const res = await fetch("http://127.0.0.1:5000/");
  return res.ok;
}

export async function analyzeImage(image: File) {
  const formData = new FormData();
  formData.append("image", image);

  const res = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.error || "Prediction failed");
  }

  return res.json();
}
