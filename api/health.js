export default function handler(_req, res) {
  res.status(200).json({
    ok: true,
    service: "ball-object-detection",
    timestamp: new Date().toISOString(),
  });
}
