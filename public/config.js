window.APP_CONFIG = {
  SUPABASE_URL: "https://lwwibjgmpoelwuvilfbz.supabase.co",
  SUPABASE_PUBLISHABLE_KEY: "sb_publishable_zVTPRjQ8RxT6A8UQ363DxQ_qKdhsOlM",
  MODELS: [
    {
      id: "model_basketball",
      label: "Basketball Detector",
      className: "basketball",
      onnxPath: "/models/model_basketball.onnx",
      imgSize: 640,
      confThreshold: 0.45,
      iouThreshold: 0.45,
    },
    {
      id: "model_tennis",
      label: "Tennis Ball Detector",
      className: "tennis_ball",
      onnxPath: "/models/model_tennis.onnx",
      imgSize: 640,
      confThreshold: 0.45,
      iouThreshold: 0.45,
    },
    {
      id: "model_golf",
      label: "Golf Ball Detector",
      className: "golf_ball",
      onnxPath: "/models/model_golf.onnx",
      imgSize: 640,
      confThreshold: 0.45,
      iouThreshold: 0.45,
    },
  ],
};