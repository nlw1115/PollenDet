using System.Globalization;
using OpenCvSharp;

namespace PollenInferenceDemo.Core;

internal static class YoloAnnotationLoader
{
    public static List<GroundTruthAnnotation> LoadForImage(
        string imagePath,
        IReadOnlyList<string> classNames,
        int imageWidth,
        int imageHeight)
    {
        if (string.IsNullOrWhiteSpace(imagePath) || imageWidth <= 0 || imageHeight <= 0)
        {
            return [];
        }

        var labelPath = ResolveLabelPath(imagePath);
        if (string.IsNullOrWhiteSpace(labelPath) || !File.Exists(labelPath))
        {
            return [];
        }

        var annotations = new List<GroundTruthAnnotation>();
        foreach (var rawLine in File.ReadLines(labelPath))
        {
            var line = rawLine.Trim();
            if (string.IsNullOrWhiteSpace(line))
            {
                continue;
            }

            var parts = line.Split([' ', '\t'], StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length < 5)
            {
                continue;
            }

            if (!int.TryParse(parts[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out var classId))
            {
                continue;
            }

            if (!TryParseDouble(parts[1], out var centerX) ||
                !TryParseDouble(parts[2], out var centerY) ||
                !TryParseDouble(parts[3], out var width) ||
                !TryParseDouble(parts[4], out var height))
            {
                continue;
            }

            var boundingBox = ToPixelRect(centerX, centerY, width, height, imageWidth, imageHeight);
            if (boundingBox.Width <= 0 || boundingBox.Height <= 0)
            {
                continue;
            }

            var className = classId >= 0 && classId < classNames.Count
                ? classNames[classId]
                : $"cls_{classId}";

            annotations.Add(new GroundTruthAnnotation(classId, className, boundingBox));
        }

        return annotations;
    }

    private static bool TryParseDouble(string raw, out double value)
    {
        return double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out value);
    }

    private static string? ResolveLabelPath(string imagePath)
    {
        foreach (var candidate in EnumerateLabelCandidates(imagePath).Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (File.Exists(candidate))
            {
                return candidate;
            }
        }

        return null;
    }

    private static IEnumerable<string> EnumerateLabelCandidates(string imagePath)
    {
        var fileStem = Path.GetFileNameWithoutExtension(imagePath);
        var sameDirectory = Path.ChangeExtension(imagePath, ".txt");
        if (!string.IsNullOrWhiteSpace(sameDirectory))
        {
            yield return sameDirectory;
        }

        var directory = Path.GetDirectoryName(imagePath);
        if (!string.IsNullOrWhiteSpace(directory))
        {
            var dirInfo = new DirectoryInfo(directory);
            if (string.Equals(dirInfo.Name, "images", StringComparison.OrdinalIgnoreCase) && dirInfo.Parent is not null)
            {
                yield return Path.Combine(dirInfo.Parent.FullName, "labels", $"{fileStem}.txt");
            }
        }

        var replacedSegment = ReplacePathSegment(imagePath, "images", "labels");
        if (!string.IsNullOrWhiteSpace(replacedSegment))
        {
            yield return Path.ChangeExtension(replacedSegment, ".txt");
        }
    }

    private static string? ReplacePathSegment(string path, string fromSegment, string toSegment)
    {
        var normalizedPath = path.Replace(Path.AltDirectorySeparatorChar, Path.DirectorySeparatorChar);
        var token = $"{Path.DirectorySeparatorChar}{fromSegment}{Path.DirectorySeparatorChar}";
        var index = normalizedPath.LastIndexOf(token, StringComparison.OrdinalIgnoreCase);
        if (index < 0)
        {
            return null;
        }

        return string.Concat(
            normalizedPath.AsSpan(0, index),
            $"{Path.DirectorySeparatorChar}{toSegment}{Path.DirectorySeparatorChar}",
            normalizedPath.AsSpan(index + token.Length));
    }

    private static Rect ToPixelRect(
        double centerX,
        double centerY,
        double width,
        double height,
        int imageWidth,
        int imageHeight)
    {
        var x1 = ClampToRange((centerX - (width / 2.0)) * imageWidth, 0, imageWidth - 1);
        var y1 = ClampToRange((centerY - (height / 2.0)) * imageHeight, 0, imageHeight - 1);
        var x2 = ClampToRange((centerX + (width / 2.0)) * imageWidth, x1 + 1, imageWidth);
        var y2 = ClampToRange((centerY + (height / 2.0)) * imageHeight, y1 + 1, imageHeight);

        return new Rect(x1, y1, Math.Max(1, x2 - x1), Math.Max(1, y2 - y1));
    }

    private static int ClampToRange(double value, int minValue, int maxValue)
    {
        var rounded = (int)Math.Round(value);
        return Math.Clamp(rounded, minValue, maxValue);
    }
}
