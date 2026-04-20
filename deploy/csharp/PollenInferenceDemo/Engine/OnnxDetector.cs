using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using PollenInferenceDemo.Core;

namespace PollenInferenceDemo.Engine;

internal sealed class OnnxDetector : IDetector
{
    private readonly AppConfig _config;
    private readonly ModelInfo _modelInfo;
    private readonly InferenceSession _session;
    private readonly int _inputW;
    private readonly int _inputH;

    public OnnxDetector(AppConfig config, ModelInfo modelInfo)
    {
        _config = config;
        _modelInfo = modelInfo;
        _inputW = modelInfo.InputWidth;
        _inputH = modelInfo.InputHeight;

        var opts = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        };
        _session = new InferenceSession(config.ModelPath, opts);
        Warmup();
    }

    public void Warmup()
    {
        var input = ImagePreprocessor.CreateWarmupInput(_inputW, _inputH);
        var tensor = new DenseTensor<float>(input, [1, 3, _inputH, _inputW]);
        var name = _session.InputNames[0];
        var named = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(name, tensor) };

        for (var i = 0; i < _config.WarmupRuns; i++)
        {
            using var _ = _session.Run(named);
        }
    }

    public InferenceResult Predict(string imagePath, float confThreshold, float nmsThreshold)
    {
        using var src = Cv2.ImRead(imagePath, ImreadModes.Color);
        if (src.Empty())
        {
            throw new FileNotFoundException($"Failed to read image: {imagePath}");
        }

        var prep = ImagePreprocessor.Prepare(src, _inputW, _inputH);
        var tensor = new DenseTensor<float>(prep.InputTensor, [1, 3, _inputH, _inputW]);
        var name = _session.InputNames[0];
        var named = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(name, tensor) };

        using var output = _session.Run(named);
        var outTensor = output[0].AsTensor<float>();
        var dims = outTensor.Dimensions.ToArray();
        var rows = dims[1];
        var cols = dims[2];
        var flat = outTensor.ToArray();

        var detections = Postprocess.DecodeYoloOutput(
            flat,
            rows,
            cols,
            confThreshold,
            nmsThreshold,
            prep.ScaleX,
            prep.ScaleY,
            prep.SrcWidth,
            prep.SrcHeight,
            _modelInfo.ClassNames);

        return new InferenceResult
        {
            OriginalImage = src.Clone(),
            Detections = detections
        };
    }

    public void Dispose()
    {
        _session.Dispose();
    }
}
