using System.Drawing;
using System.IO;
using OpenCvSharp;
using PollenInferenceDemo.Core;

namespace PollenInferenceDemo.Vis;

internal static class ResultRenderer
{
    public static Mat DrawDetections(
        InferenceResult result,
        DetectionRenderOptions? options = null,
        IReadOnlyCollection<GroundTruthAnnotation>? annotations = null)
    {
        return DrawDetections(result.OriginalImage, result.Detections, options, annotations);
    }

    public static Mat DrawDetections(
        Mat sourceImage,
        IReadOnlyCollection<Detection> detections,
        DetectionRenderOptions? options = null,
        IReadOnlyCollection<GroundTruthAnnotation>? annotations = null)
    {
        var renderOptions = options ?? DetectionRenderOptions.Default;
        var canvas = sourceImage.Clone();
        if (detections.Count == 0 && (!renderOptions.ShowAnnotations || annotations is null || annotations.Count == 0))
        {
            return canvas;
        }

        var metrics = CreateDrawingMetrics(canvas, renderOptions);
        foreach (var detection in detections)
        {
            if (renderOptions.ShowBoxes)
            {
                Cv2.Rectangle(canvas, detection.BoundingBox, ToScalar(renderOptions.BoxColor), metrics.BoxThickness, LineTypes.AntiAlias);
            }

            DrawAnnotationTexts(canvas, detection, renderOptions, metrics);
        }

        if (renderOptions.ShowAnnotations && annotations is not null)
        {
            foreach (var annotation in annotations)
            {
                DrawGroundTruthAnnotation(canvas, annotation, renderOptions, metrics);
            }
        }

        return canvas;
    }

    public static Mat DrawGroundTruths(
        Mat sourceImage,
        IReadOnlyCollection<GroundTruthAnnotation> annotations,
        DetectionRenderOptions? options = null)
    {
        var renderOptions = options ?? DetectionRenderOptions.Default;
        var canvas = sourceImage.Clone();
        if (!renderOptions.ShowAnnotations || annotations.Count == 0)
        {
            return canvas;
        }

        var metrics = CreateDrawingMetrics(canvas, renderOptions);
        foreach (var annotation in annotations)
        {
            DrawGroundTruthAnnotation(canvas, annotation, renderOptions, metrics);
        }

        return canvas;
    }

    public static Bitmap ToBitmap(Mat mat)
    {
        var encoded = mat.ToBytes(".bmp");
        using var ms = new MemoryStream(encoded);
        using var temp = new Bitmap(ms);
        return new Bitmap(temp);
    }

    private static void DrawAnnotationTexts(Mat canvas, Detection detection, DetectionRenderOptions options, DrawingMetrics metrics)
    {
        var annotations = BuildAnnotations(detection, options, metrics);
        if (annotations.Count == 0)
        {
            return;
        }

        DrawInlineTextAnnotations(canvas, detection.BoundingBox, annotations, metrics.TextGap, metrics.AnnotationOffset);
    }

    private static List<AnnotationText> BuildAnnotations(Detection detection, DetectionRenderOptions options, DrawingMetrics metrics)
    {
        var annotations = new List<AnnotationText>(2);
        if (options.ShowLabels && !string.IsNullOrWhiteSpace(detection.ClassName))
        {
            annotations.Add(CreateAnnotationText(
                detection.ClassName,
                options.LabelColor,
                metrics.LabelFontScale,
                metrics.LabelTextThickness));
        }

        if (options.ShowScores)
        {
            annotations.Add(CreateAnnotationText(
                $"{detection.Confidence:F2}",
                options.ScoreColor,
                metrics.ScoreFontScale,
                metrics.ScoreTextThickness));
        }

        return annotations;
    }

    private static void DrawGroundTruthAnnotation(
        Mat canvas,
        GroundTruthAnnotation annotation,
        DetectionRenderOptions options,
        DrawingMetrics metrics)
    {
        Cv2.Rectangle(canvas, annotation.BoundingBox, ToScalar(options.AnnotationColor), metrics.AnnotationBoxThickness, LineTypes.AntiAlias);

        var texts = new List<AnnotationText>(1)
        {
            CreateAnnotationText(
                $"GT: {annotation.ClassName}",
                options.AnnotationColor,
                metrics.AnnotationFontScale,
                metrics.AnnotationTextThickness)
        };

        DrawInlineTextAnnotations(canvas, annotation.BoundingBox, texts, metrics.TextGap, metrics.AnnotationOffset);
    }

    private static void DrawInlineTextAnnotations(
        Mat canvas,
        Rect anchorBox,
        IReadOnlyList<AnnotationText> annotations,
        int textGap,
        int annotationOffset)
    {
        if (annotations.Count == 0)
        {
            return;
        }

        var totalWidth = annotations.Sum(x => x.Size.Width) + textGap * (annotations.Count - 1);
        var maxHeight = annotations.Max(x => x.Size.Height);

        var x = Math.Max(0, anchorBox.Left);
        if (x + totalWidth > canvas.Width)
        {
            x = Math.Max(0, canvas.Width - totalWidth - 1);
        }

        var y = anchorBox.Top - maxHeight - annotationOffset;
        if (y < 0)
        {
            y = Math.Min(
                Math.Max(0, anchorBox.Top + annotationOffset),
                Math.Max(0, canvas.Height - maxHeight - 1));
        }
        else
        {
            y = Math.Min(y, Math.Max(0, canvas.Height - maxHeight - 1));
        }

        foreach (var annotation in annotations)
        {
            var baselineY = Math.Min(canvas.Height - 1, y + annotation.Size.Height);
            Cv2.PutText(
                canvas,
                annotation.Text,
                new OpenCvSharp.Point(x, baselineY),
                HersheyFonts.HersheySimplex,
                annotation.FontScale,
                ToScalar(annotation.Color),
                annotation.TextThickness,
                LineTypes.AntiAlias);

            x += annotation.Size.Width + textGap;
        }
    }

    private static AnnotationText CreateAnnotationText(string text, Color color, double fontScale, int textThickness)
    {
        var textSize = Cv2.GetTextSize(text, HersheyFonts.HersheySimplex, fontScale, textThickness, out _);
        return new AnnotationText(text, color, fontScale, textThickness, textSize);
    }

    private static DrawingMetrics CreateDrawingMetrics(Mat canvas, DetectionRenderOptions options)
    {
        var shortEdge = Math.Max(1, Math.Min(canvas.Width, canvas.Height));
        var baseFontScale = Math.Clamp(shortEdge / 1200.0, 0.55, 0.9);
        var baseBoxThickness = Math.Max(2, (int)Math.Round(shortEdge / 420.0));
        var baseTextThickness = Math.Max(1, baseBoxThickness - 1);
        var boxThickness = Math.Max(1, (int)Math.Round(baseBoxThickness * options.BoxThicknessScalePercent / 100.0));
        var labelFontScale = Math.Max(0.35, baseFontScale * options.LabelFontScalePercent / 100.0);
        var scoreFontScale = Math.Max(0.35, baseFontScale * options.ScoreFontScalePercent / 100.0);
        var labelTextThickness = Math.Max(1, (int)Math.Round(baseTextThickness * options.LabelFontScalePercent / 100.0));
        var scoreTextThickness = Math.Max(1, (int)Math.Round(baseTextThickness * options.ScoreFontScalePercent / 100.0));
        var annotationFontScale = Math.Max(0.35, baseFontScale * options.LabelFontScalePercent / 100.0);
        var annotationTextThickness = Math.Max(1, (int)Math.Round(baseTextThickness * options.LabelFontScalePercent / 100.0));
        var annotationBoxThickness = Math.Max(1, Math.Max(boxThickness - 1, baseTextThickness));

        return new DrawingMetrics(
            boxThickness,
            labelFontScale,
            labelTextThickness,
            scoreFontScale,
            scoreTextThickness,
            annotationFontScale,
            annotationTextThickness,
            annotationBoxThickness,
            TextGap: Math.Max(8, boxThickness * 3),
            AnnotationOffset: Math.Max(6, boxThickness * 2));
    }

    private static Scalar ToScalar(Color color)
    {
        return new Scalar(color.B, color.G, color.R);
    }

    private readonly record struct DrawingMetrics(
        int BoxThickness,
        double LabelFontScale,
        int LabelTextThickness,
        double ScoreFontScale,
        int ScoreTextThickness,
        double AnnotationFontScale,
        int AnnotationTextThickness,
        int AnnotationBoxThickness,
        int TextGap,
        int AnnotationOffset);

    private readonly record struct AnnotationText(
        string Text,
        Color Color,
        double FontScale,
        int TextThickness,
        OpenCvSharp.Size Size);
}
