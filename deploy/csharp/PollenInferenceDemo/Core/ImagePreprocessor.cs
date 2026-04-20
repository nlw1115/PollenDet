using OpenCvSharp;

namespace PollenInferenceDemo.Core;

internal static class ImagePreprocessor
{
    internal sealed class PrepResult
    {
        public required float[] InputTensor { get; init; }
        public required float ScaleX { get; init; }
        public required float ScaleY { get; init; }
        public required int SrcWidth { get; init; }
        public required int SrcHeight { get; init; }
    }

    public static PrepResult Prepare(Mat bgr, int inputW, int inputH)
    {
        var srcW = bgr.Width;
        var srcH = bgr.Height;
        var resized = new Mat();
        Cv2.Resize(bgr, resized, new OpenCvSharp.Size(inputW, inputH), 0, 0, InterpolationFlags.Linear);
        Cv2.CvtColor(resized, resized, ColorConversionCodes.BGR2RGB);

        var chw = new float[3 * inputW * inputH];
        var idxR = 0;
        var idxG = inputW * inputH;
        var idxB = 2 * inputW * inputH;

        for (var y = 0; y < inputH; y++)
        {
            for (var x = 0; x < inputW; x++)
            {
                var px = resized.At<Vec3b>(y, x); // RGB after conversion
                chw[idxR++] = px.Item0 / 255.0f;
                chw[idxG++] = px.Item1 / 255.0f;
                chw[idxB++] = px.Item2 / 255.0f;
            }
        }

        resized.Dispose();

        return new PrepResult
        {
            InputTensor = chw,
            ScaleX = (float)srcW / inputW,
            ScaleY = (float)srcH / inputH,
            SrcWidth = srcW,
            SrcHeight = srcH
        };
    }

    public static float[] CreateWarmupInput(int inputW, int inputH)
    {
        var random = new Random(123);
        var data = new float[3 * inputW * inputH];
        for (var i = 0; i < data.Length; i++)
        {
            data[i] = (float)random.NextDouble();
        }
        return data;
    }
}
