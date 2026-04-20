using System.Text.Json;

namespace PollenInferenceDemo.Core;

internal enum InferenceEngine
{
    Onnx,
    OpenVino
}

internal sealed class AppConfig
{
    public InferenceEngine Engine { get; init; } = InferenceEngine.Onnx;
    public string ModelPath { get; init; } = string.Empty;
    public string ClassNamesPath { get; init; } = GetDefaultClassNamesPath();
    public string? ModelInfoPath { get; init; } = GetDefaultModelInfoPath();
    public int WarmupRuns { get; init; } = 10;

    public static string ProjectRoot => FindProjectRoot();

    public static string GetDefaultClassNamesPath()
    {
        return Path.Combine(ProjectRoot, "deploy", "csharp", "PollenInferenceDemo", "assets", "classes.txt");
    }

    public static string? GetDefaultModelInfoPath()
    {
        var outputsRoot = Path.Combine(ProjectRoot, "artifacts", "outputs");
        var latestOutputModelInfo = FindLatestOutputFile(
            outputsRoot,
            "model_info.json",
            path => string.Equals(Path.GetFileName(Path.GetDirectoryName(path)), "export", StringComparison.OrdinalIgnoreCase));
        if (!string.IsNullOrWhiteSpace(latestOutputModelInfo))
        {
            return latestOutputModelInfo;
        }

        var candidate = Path.Combine(ProjectRoot, "artifacts", "models", "model_info.json");
        return File.Exists(candidate) ? candidate : null;
    }

    public static string GetDefaultModelPath(InferenceEngine engine, string? modelInfoPath)
    {
        var pathFromMeta = TryGetModelPathFromMetadata(engine, modelInfoPath);
        if (!string.IsNullOrWhiteSpace(pathFromMeta))
        {
            return pathFromMeta;
        }

        var outputsRoot = Path.Combine(ProjectRoot, "artifacts", "outputs");
        var latestOutputPath = engine switch
        {
            InferenceEngine.Onnx => FindLatestOutputFile(
                outputsRoot,
                "model_fp16.onnx",
                path => string.Equals(Path.GetFileName(Path.GetDirectoryName(path)), "export", StringComparison.OrdinalIgnoreCase)),
            InferenceEngine.OpenVino => FindLatestOutputFile(
                outputsRoot,
                "model.xml",
                path => string.Equals(Path.GetFileName(Path.GetDirectoryName(path)), "openvino", StringComparison.OrdinalIgnoreCase)),
            _ => null
        };
        if (!string.IsNullOrWhiteSpace(latestOutputPath))
        {
            return latestOutputPath;
        }

        return engine switch
        {
            InferenceEngine.Onnx => Path.Combine(ProjectRoot, "artifacts", "models", "onnx", "best_fp16.onnx"),
            InferenceEngine.OpenVino => Path.Combine(ProjectRoot, "artifacts", "models", "openvino_fp16", "best", "best.xml"),
            _ => string.Empty
        };
    }

    private static string? TryGetModelPathFromMetadata(InferenceEngine engine, string? modelInfoPath)
    {
        if (string.IsNullOrWhiteSpace(modelInfoPath) || !File.Exists(modelInfoPath))
        {
            return null;
        }

        var json = File.ReadAllText(modelInfoPath);
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        var key = engine == InferenceEngine.Onnx ? "onnx_fp16" : "openvino_xml";

        if (!root.TryGetProperty(key, out var node) || node.ValueKind != JsonValueKind.String)
        {
            return null;
        }

        var raw = node.GetString();
        if (string.IsNullOrWhiteSpace(raw))
        {
            return null;
        }

        return Path.GetFullPath(raw);
    }

    private static string? FindLatestOutputFile(string root, string pattern, Func<string, bool> filter)
    {
        if (!Directory.Exists(root))
        {
            return null;
        }

        string? latestPath = null;
        var latestWriteTime = DateTime.MinValue;

        foreach (var path in Directory.EnumerateFiles(root, pattern, SearchOption.AllDirectories))
        {
            if (!filter(path))
            {
                continue;
            }

            var writeTime = File.GetLastWriteTimeUtc(path);
            if (writeTime <= latestWriteTime)
            {
                continue;
            }

            latestWriteTime = writeTime;
            latestPath = path;
        }

        return latestPath;
    }

    private static string FindProjectRoot()
    {
        var dir = AppContext.BaseDirectory;
        var d = new DirectoryInfo(dir);
        while (d is not null)
        {
            if (Directory.Exists(Path.Combine(d.FullName, "scripts")) &&
                Directory.Exists(Path.Combine(d.FullName, "artifacts")))
            {
                return d.FullName;
            }

            d = d.Parent;
        }

        return Directory.GetCurrentDirectory();
    }
}

internal sealed class ModelInfo
{
    public int InputWidth { get; init; } = 640;
    public int InputHeight { get; init; } = 640;
    public string InputName { get; init; } = "images";
    public string OutputName { get; init; } = "output0";
    public string[] ClassNames { get; init; } = ["Fertile", "Sterile"];

    public static ModelInfo Load(AppConfig config)
    {
        if (!string.IsNullOrWhiteSpace(config.ModelInfoPath) && File.Exists(config.ModelInfoPath))
        {
            var json = File.ReadAllText(config.ModelInfoPath);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            var width = TryInt(root, "input_width", 640);
            var height = TryInt(root, "input_height", 640);
            var inputName = TryString(root, "input_name", "images");
            var outputName = TryString(root, "output_name", "output0");
            var classes = TryArray(root, "class_names") ?? LoadClasses(config.ClassNamesPath);

            return new ModelInfo
            {
                InputWidth = width,
                InputHeight = height,
                InputName = inputName,
                OutputName = outputName,
                ClassNames = classes
            };
        }

        return new ModelInfo
        {
            ClassNames = LoadClasses(config.ClassNamesPath)
        };
    }

    private static int TryInt(JsonElement root, string name, int fallback)
    {
        if (root.TryGetProperty(name, out var p) && p.ValueKind == JsonValueKind.Number && p.TryGetInt32(out var v))
        {
            return v;
        }

        return fallback;
    }

    private static string TryString(JsonElement root, string name, string fallback)
    {
        if (root.TryGetProperty(name, out var p) && p.ValueKind == JsonValueKind.String)
        {
            return p.GetString() ?? fallback;
        }

        return fallback;
    }

    private static string[]? TryArray(JsonElement root, string name)
    {
        if (!root.TryGetProperty(name, out var p) || p.ValueKind != JsonValueKind.Array)
        {
            return null;
        }

        var list = new List<string>();
        foreach (var item in p.EnumerateArray())
        {
            if (item.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(item.GetString()))
            {
                list.Add(item.GetString()!);
            }
        }

        return list.Count > 0 ? list.ToArray() : null;
    }

    private static string[] LoadClasses(string classPath)
    {
        if (!File.Exists(classPath))
        {
            return ["Fertile", "Sterile"];
        }

        var lines = File.ReadAllLines(classPath)
            .Select(x => x.Trim())
            .Where(x => !string.IsNullOrWhiteSpace(x))
            .ToArray();
        return lines.Length > 0 ? lines : ["Fertile", "Sterile"];
    }
}
