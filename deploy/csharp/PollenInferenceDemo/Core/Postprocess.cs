using OpenCvSharp;

namespace PollenInferenceDemo.Core;

internal static class Postprocess
{
    public static List<Detection> DecodeYoloOutput(
        float[] output,
        int rows,
        int cols,
        float confThr,
        float nmsThr,
        float scaleX,
        float scaleY,
        int srcW,
        int srcH,
        string[] classNames)
    {
        // Expected row format: [x1, y1, x2, y2, conf, cls]
        var candidates = new List<(int cls, float conf, Rect box)>();
        for (var i = 0; i < rows; i++)
        {
            var off = i * cols;
            var conf = output[off + 4];
            if (conf < confThr)
            {
                continue;
            }

            var clsId = (int)MathF.Round(output[off + 5]);
            var x1 = output[off];
            var y1 = output[off + 1];
            var x2 = output[off + 2];
            var y2 = output[off + 3];

            var left = ClampToInt(x1 * scaleX, 0, srcW - 1);
            var top = ClampToInt(y1 * scaleY, 0, srcH - 1);
            var right = ClampToInt(x2 * scaleX, 0, srcW - 1);
            var bottom = ClampToInt(y2 * scaleY, 0, srcH - 1);

            if (right <= left || bottom <= top)
            {
                continue;
            }

            candidates.Add((clsId, conf, new Rect(left, top, right - left, bottom - top)));
        }

        // Class-wise NMS
        var final = new List<Detection>();
        foreach (var grp in candidates.GroupBy(x => x.cls))
        {
            var sorted = grp.OrderByDescending(x => x.conf).ToList();
            var kept = new List<(int cls, float conf, Rect box)>();
            while (sorted.Count > 0)
            {
                var best = sorted[0];
                kept.Add(best);
                sorted.RemoveAt(0);
                sorted = sorted.Where(x => IoU(best.box, x.box) < nmsThr).ToList();
            }

            foreach (var d in kept)
            {
                var name = d.cls >= 0 && d.cls < classNames.Length ? classNames[d.cls] : $"cls_{d.cls}";
                final.Add(new Detection(d.cls, name, d.conf, d.box));
            }
        }

        return final.OrderByDescending(x => x.Confidence).ToList();
    }

    private static int ClampToInt(float value, int min, int max)
    {
        var v = (int)MathF.Round(value);
        if (v < min) return min;
        if (v > max) return max;
        return v;
    }

    private static float IoU(Rect a, Rect b)
    {
        var interX1 = Math.Max(a.Left, b.Left);
        var interY1 = Math.Max(a.Top, b.Top);
        var interX2 = Math.Min(a.Right, b.Right);
        var interY2 = Math.Min(a.Bottom, b.Bottom);
        var interW = Math.Max(0, interX2 - interX1);
        var interH = Math.Max(0, interY2 - interY1);
        var inter = interW * interH;
        var union = a.Width * a.Height + b.Width * b.Height - inter;
        if (union <= 0) return 0;
        return (float)inter / union;
    }
}

