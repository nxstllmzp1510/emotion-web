"use client";

import { useEffect, useRef, useState } from "react";
import * as ort from "onnxruntime-web";

const SIZE = 64; // ต้องตรงกับโมเดล ONNX

export default function Home() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const [session, setSession] = useState<ort.InferenceSession | null>(null);
  const [classes, setClasses] = useState<string[]>([]);
  const [emotion, setEmotion] = useState<string>("—");

  useEffect(() => {
    ort.env.logLevel = "error";

    // เปิดกล้อง
    navigator.mediaDevices.getUserMedia({ video: true }).then((stream) => {
      if (videoRef.current) videoRef.current.srcObject = stream;
    });

    // โหลด classes
    fetch("/models/classes.json")
      .then((res) => res.json())
      .then(setClasses);

    // โหลดโมเดล
    ort.InferenceSession.create("/models/emotion_yolo11n_cls.onnx")
      .then(setSession);
  }, []);

  const predict = async () => {
    if (!session || !videoRef.current || !canvasRef.current || classes.length === 0) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d")!;
    canvas.width = SIZE;
    canvas.height = SIZE;

    ctx.drawImage(videoRef.current, 0, 0, SIZE, SIZE);
    const imgData = ctx.getImageData(0, 0, SIZE, SIZE).data;

    const input = new Float32Array(SIZE * SIZE * 3);
    for (let i = 0; i < SIZE * SIZE; i++) {
      input[i * 3] = imgData[i * 4] / 255;
      input[i * 3 + 1] = imgData[i * 4 + 1] / 255;
      input[i * 3 + 2] = imgData[i * 4 + 2] / 255;
    }

    const tensor = new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]);
    const feeds: Record<string, ort.Tensor> = {};
    feeds[session.inputNames[0]] = tensor;

    const output = await session.run(feeds);
    const scores = Array.from(Object.values(output)[0].data as Float32Array);
    const maxIdx = scores.indexOf(Math.max(...scores));

    setEmotion(classes[maxIdx]);
  };

  return (
    <main
      style={{
        minHeight: "100vh",
        background: "linear-gradient(135deg, #667eea, #764ba2)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        fontFamily: "sans-serif",
      }}
    >
      <div
        style={{
          background: "#fff",
          borderRadius: 16,
          padding: 24,
          width: 420,
          boxShadow: "0 10px 30px rgba(0,0,0,0.2)",
          textAlign: "center",
        }}
      >
        <h1 style={{ marginBottom: 8 }}>🎭 Emotion Detection</h1>
        <p style={{ color: "#666", marginBottom: 16 }}>
          Real-time emotion recognition with YOLO + ONNX
        </p>

        <video
          ref={videoRef}
          autoPlay
          playsInline
          style={{
            width: "100%",
            borderRadius: 12,
            border: "2px solid #eee",
            marginBottom: 16,
          }}
        />

        <button
          onClick={predict}
          style={{
            width: "100%",
            padding: "12px 0",
            borderRadius: 10,
            border: "none",
            background: "#667eea",
            color: "#fff",
            fontSize: 16,
            cursor: "pointer",
            marginBottom: 16,
          }}
        >
          🔍 Predict Emotion
        </button>

        <div
          style={{
            fontSize: 22,
            fontWeight: "bold",
            padding: 12,
            borderRadius: 10,
            background: "#f3f4f6",
          }}
        >
          Emotion: <span style={{ color: "#667eea" }}>{emotion}</span>
        </div>

        <canvas ref={canvasRef} style={{ display: "none" }} />
      </div>
    </main>
  );
}
