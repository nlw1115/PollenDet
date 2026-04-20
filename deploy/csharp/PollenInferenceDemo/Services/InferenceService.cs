using System.Diagnostics;
using PollenInferenceDemo.Core;
using PollenInferenceDemo.Engine;

namespace PollenInferenceDemo.Services;

internal sealed class InferenceService : IDisposable
{
    private readonly SemaphoreSlim _lock = new(1, 1);
    private IDetector? _detector;

    public bool IsModelLoaded => _detector is not null;
    public InferenceEngine LoadedEngine { get; private set; } = InferenceEngine.Onnx;
    public string LoadedModelPath { get; private set; } = string.Empty;

    public async Task LoadModelAsync(AppConfig config, CancellationToken cancellationToken = default)
    {
        await _lock.WaitAsync(cancellationToken);
        try
        {
            _detector?.Dispose();
            _detector = null;

            var detector = await Task.Run(() => DetectorFactory.Create(config), cancellationToken);
            _detector = detector;
            LoadedEngine = config.Engine;
            LoadedModelPath = config.ModelPath;
        }
        finally
        {
            _lock.Release();
        }
    }

    public async Task<(InferenceResult Result, long ElapsedMs)> PredictAsync(
        string imagePath,
        float confThreshold,
        float nmsThreshold,
        CancellationToken cancellationToken = default)
    {
        await _lock.WaitAsync(cancellationToken);
        try
        {
            if (_detector is null)
            {
                throw new InvalidOperationException("Model is not loaded.");
            }

            var detector = _detector;
            var sw = Stopwatch.StartNew();
            var result = await Task.Run(() => detector.Predict(imagePath, confThreshold, nmsThreshold), cancellationToken);
            sw.Stop();

            return (result, sw.ElapsedMilliseconds);
        }
        finally
        {
            _lock.Release();
        }
    }

    public void Dispose()
    {
        _detector?.Dispose();
        _lock.Dispose();
    }
}
