using OpenCvSharp;

namespace PollenInferenceDemo.Core;

internal sealed record Detection(
    int ClassId,
    string ClassName,
    float Confidence,
    Rect BoundingBox
);

internal sealed record GroundTruthAnnotation(
    int ClassId,
    string ClassName,
    Rect BoundingBox
);

internal sealed class InferenceResult
{
    public required Mat OriginalImage { get; init; }
    public required List<Detection> Detections { get; init; }
}

internal interface IDetector : IDisposable
{
    void Warmup();
    InferenceResult Predict(string imagePath, float confThreshold, float nmsThreshold);
}
