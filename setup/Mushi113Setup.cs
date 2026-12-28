// Mushi113 setup: builds the port on the player's own PC, from their own disc. The port can't be shared as an
// exe (the recompiled code is a translation of the game), so this sets up what the build needs and runs it:
// a portable toolchain (get-toolchain.ps1, built in) and the Visual C++ runtime, the Mushi113 source, the game's
// files from the disc image, with the English translation if wanted, and the build (build.ps1). Then it starts
// the game with the chosen options. Built by build.bat with the .NET Framework 4 C# compiler that ships with
// Windows. This file is the setup itself and its command line; SetupWindow.cs is the window.
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;

[assembly: System.Reflection.AssemblyTitle("Mushi113 Setup")]
[assembly: System.Reflection.AssemblyDescription("Builds the Mushi113 PC port from your own game disc")]
[assembly: System.Reflection.AssemblyProduct("Mushi113")]
[assembly: System.Reflection.AssemblyCompany("Mushi113 project")]
[assembly: System.Reflection.AssemblyCopyright("GNU GPL v3, github.com/d4rksp4rt4n/Mushi113")]
[assembly: System.Reflection.AssemblyVersion(Setup.Version + ".0")]
[assembly: System.Reflection.AssemblyFileVersion(Setup.Version + ".0")]
[assembly: System.Reflection.AssemblyInformationalVersion(Setup.Version)]
[assembly: System.Runtime.Versioning.TargetFramework(".NETFramework,Version=v4.8")]  // per-monitor DPI needs it

// What <root>\mushi113.ini keeps.
class Options
{
    public string Language = "en";   // en or jp
    public string Disc = "";         // the image the files came from: the other language needs it again
    public int Scale = 3;            // PS2X_GS_SCALE: 0 the PS2's own resolution, or times that
    public bool Fullscreen = true;
    public bool Widescreen = false;
}

class Setup
{
    public const string Version = "1.4";
    const string Project = "d4rksp4rt4n/Mushi113";
    public const string MsLicense = "https://go.microsoft.com/fwlink/?LinkId=2086102";
    public const string TranslationPage = "https://github.com/tehmugi/patches_release";
    // The translation by Mugi, NCDyson and Bunkai, from their own repository, at the version this was tested with.
    const string TranslationUrl = "https://raw.githubusercontent.com/tehmugi/patches_release/801a3952ff48a1ddb5e8b7c183103eaabcaf44f2/Tairyou%20Jigoku/jigoku.eng.v1.00.rar";
    const string TranslationSha256 = "0949BD26CC343B23B2B29C2B4F675B69A1EC8E07F1C64553E7ABF1B2F270A904";
    const string TranslationPatch = "tairyou.jigoku.eng.v1.00.xdelta";
    // CRC-32 of the disc image (redump.info/disc/91141), of the translated one, and of both as 2048-byte sectors.
    const uint JapaneseBin = 0x62F40224, EnglishBin = 0x37A00CAE, JapaneseIso = 0x454217DD, EnglishIso = 0x0E9E2181;
    const long BinSize = 279859776, IsoSize = 243687424;
    const long NeededBytes = 8L << 30;
    const string Elf = "SLPS_204.88";

    // Where the setup's exe is; setup.log goes there.
    static readonly string Here = Path.GetDirectoryName(System.Reflection.Assembly.GetExecutingAssembly().Location);

    // Where things go: <root>\Mushi113 (source), tools, disc, generated and build.
    // Run from the source's setup folder, the root is the folder above the source.
    public string Root { get; private set; }
    public string Repo { get; private set; }
    public readonly bool InRepo;
    public readonly Options Options = new Options();
    string Toolchain { get { return Path.Combine(Root, @"tools\toolchain"); } }
    string Language { get { return Options.Language; } }
    string Iso { get { return Path.Combine(Root, "disc", Language + ".iso"); } }
    string GameFolder { get { return Path.Combine(Root, "disc", Language); } }
    string GameExe { get { return Path.Combine(Root, "build", Language, @"ps2xRuntime\Release\ps2EntryRunner.exe"); } }
    // Written last: the source commit the build was made from.
    string Marker { get { return Path.Combine(Root, "build", Language + ".built"); } }
    // Written last by a --prepare that worked, with the setup version and language: a new release builds again.
    string Prepared { get { return Path.Combine(Root, ".mushi113-built"); } }
    string OptionsFile { get { return Path.Combine(Root, "mushi113.ini"); } }

    // RecompLauncher (and anyone without the window): --prepare sets up and builds, printing
    // "progress <0..1> <text>" lines; --play starts the built game and returns its exit code.
    static TextWriter cli;
    public static readonly bool Launcher = Environment.GetEnvironmentVariable("RECOMPLAUNCHER") == "1";
    static bool acceptMs;

    // Set by the window; unused from the command line.
    public Action<string> Logged;                // a line for its log (any thread)
    public Action<int> Step = i => { };          // which build step started (any thread)
    public Func<bool> AskLicense;                // ask the player to accept Microsoft's license
    public bool LicenseDeclined;

    [STAThread]
    static int Main(string[] args)
    {
        bool prepare = args.Contains("--prepare"), play = args.Contains("--play");
        if (!prepare && !play) return ShowWindow();
        cli = TextWriter.Synchronized(new StreamWriter(Console.OpenStandardOutput(), new UTF8Encoding(false)) { AutoFlush = true });
        try
        {
            var setup = new Setup();
            string root = Arg(args, "--root"), language = Arg(args, "--language");
            if (root != null) setup.SetRoot(root);
            if (language != null && language != "en" && language != "jp") { cli.WriteLine("--language is en or jp."); return 1; }
            if (language != null) setup.Options.Language = language;
            if (play)
            {
                using (var p = setup.Play())
                {
                    if (p == null) return 1;
                    p.WaitForExit();
                    return p.ExitCode;
                }
            }
            acceptMs = args.Contains("--accept-microsoft-license");
            return setup.Prepare(Arg(args, "--game")) ? 0 : 1;
        }
        catch (Exception e) { cli.WriteLine("Error: " + e.Message); return 1; }
    }
    static int ShowWindow() { SetupWindow.Run(new Setup()); return 0; }  // apart, so the command line loads no UI
    bool Prepare(string disc)
    {
        string now = Version + " " + Language;
        if (Built() && File.Exists(Prepared) && File.ReadAllText(Prepared).Trim() == now) { Progress(1, "Already built"); return true; }
        File.Delete(Prepared);
        if (!InstallTools() || !SetUp(disc)) return false;
        File.WriteAllText(Prepared, now);
        Progress(1, "Ready");
        return true;
    }
    static string Arg(string[] args, string name)
    {
        var a = args.LastOrDefault(x => x.StartsWith(name + "="));
        return a == null ? null : a.Substring(name.Length + 1).Trim('"');
    }
    static void Progress(double at, string text)
    {
        if (cli != null) cli.WriteLine("progress " + at.ToString("0.00", System.Globalization.CultureInfo.InvariantCulture) + " " + text);
    }

    Setup()
    {
        string up = Path.GetDirectoryName(Here);
        InRepo = up != null && File.Exists(Path.Combine(up, @"game\en\config.toml"));
        Repo = InRepo ? up : Path.Combine(Here, "Mushi113");
        Root = InRepo ? Path.GetDirectoryName(up) : Here;
        LoadOptions();
    }

    // Another folder for everything; false if it stays as it is.
    public bool SetRoot(string path)
    {
        if (InRepo || string.IsNullOrWhiteSpace(path)) return false;
        string full;
        try { full = Path.GetFullPath(path.Trim()); } catch { return false; }
        if (string.Equals(full, Root, StringComparison.OrdinalIgnoreCase)) return false;
        Root = full;
        Repo = Path.Combine(Root, "Mushi113");
        LoadOptions();
        return true;
    }

    // ---- options ----
    void LoadOptions()
    {
        if (!File.Exists(OptionsFile)) return;
        foreach (var line in File.ReadAllLines(OptionsFile))
        {
            int at = line.IndexOf('=');
            if (at < 0) continue;
            string key = line.Substring(0, at).Trim(), value = line.Substring(at + 1).Trim();
            int n;
            if (key == "language" && (value == "en" || value == "jp")) Options.Language = value;
            else if (key == "disc") Options.Disc = value;
            else if (key == "scale" && int.TryParse(value, out n) && n >= 0 && n <= 8) Options.Scale = n;
            else if (key == "fullscreen") Options.Fullscreen = value == "1";
            else if (key == "widescreen") Options.Widescreen = value == "1";
        }
    }
    public void SaveOptions()
    {
        if (!Directory.Exists(Root)) return;
        File.WriteAllLines(OptionsFile, new[] { "language=" + Options.Language, "disc=" + Options.Disc, "scale=" + Options.Scale, "fullscreen=" + (Options.Fullscreen ? 1 : 0), "widescreen=" + (Options.Widescreen ? 1 : 0) });
    }

    // ---- update check: a newer setup release, or new source commits (setting up again gets them) ----
    // found(text, url) is called on a background thread; url is null for new source commits.
    public void CheckUpdates(Action<string, string> found)
    {
        var t = new Thread(() =>
        {
            try
            {
                string release = GitHub("releases/latest");
                var tag = Regex.Match(release, "\"tag_name\"\\s*:\\s*\"setup-v([0-9.]+)\"");
                var page = Regex.Match(release, "\"html_url\"\\s*:\\s*\"(https://github.com/[^\"]+/releases/tag/[^\"]+)\"");
                if (tag.Success && page.Success && new System.Version(tag.Groups[1].Value) > new System.Version(Version))
                {
                    found("Setup " + tag.Groups[1].Value + " is out: download it", page.Groups[1].Value);
                    return;
                }
                string local = InRepo ? null : LocalHead();
                if (local == null) return;
                var remote = Regex.Match(GitHub("commits/HEAD"), "\"sha\"\\s*:\\s*\"([0-9a-f]{40})\"");
                if (remote.Success && remote.Groups[1].Value != local) found("Game update available", null);
            }
            catch { }  // offline or rate limited: no notice
        });
        t.IsBackground = true;
        t.Start();
    }
    static string GitHub(string path)
    {
        using (var w = Web())
        {
            w.Headers[HttpRequestHeader.Accept] = "application/vnd.github+json";
            return w.DownloadString("https://api.github.com/repos/" + Project + "/" + path);
        }
    }
    static WebClient Web()
    {
        ServicePointManager.SecurityProtocol |= SecurityProtocolType.Tls12;
        var w = new WebClient();
        w.Headers[HttpRequestHeader.UserAgent] = "Mushi113-setup";
        return w;
    }
    // The source's checked-out commit, read from .git (no Git needed).
    string LocalHead()
    {
        try
        {
            string git = Path.Combine(Repo, ".git"), head = File.ReadAllText(Path.Combine(git, "HEAD")).Trim();
            if (!head.StartsWith("ref: ")) return head;
            string name = head.Substring(5), loose = Path.Combine(git, name.Replace('/', '\\'));
            if (File.Exists(loose)) return File.ReadAllText(loose).Trim();
            var packed = File.ReadAllLines(Path.Combine(git, "packed-refs")).FirstOrDefault(l => l.EndsWith(" " + name));
            return packed == null ? null : packed.Split(' ')[0];
        }
        catch { return null; }
    }

    // ---- state ----
    // get-toolchain.ps1 marks each part it finished.
    public bool ToolchainReady()
    {
        return new[] { "llvm", "xwin", "cmake", "ninja", "git", "python", "msvc" }.All(d => File.Exists(Path.Combine(Toolchain, d, ".done")))
            && File.Exists(Path.Combine(Toolchain, @"llvm\bin\clang-cl.exe"));
    }
    // The game needs the Visual C++ runtime at least as new as the one it's built with.
    public static bool RuntimeReady()
    {
        try
        {
            string dll = Path.Combine(Environment.SystemDirectory, "msvcp140_atomic_wait.dll");
            if (!File.Exists(dll)) return false;
            var v = FileVersionInfo.GetVersionInfo(dll);
            return v.FileMajorPart > 14 || v.FileMajorPart == 14 && v.FileMinorPart >= 52;
        }
        catch { return false; }
    }
    public bool SourceReady() { return File.Exists(Path.Combine(Repo, @"game\en\config.toml")); }
    // <language>.iso is moved into place after its files are out and its checksum was right.
    public bool GameReady() { return File.Exists(Iso) && new FileInfo(Iso).Length == IsoSize && File.Exists(Path.Combine(GameFolder, Elf)); }
    public bool Built() { return File.Exists(GameExe) && File.Exists(Marker) && GameReady(); }

    // ---- running things ----
    StreamWriter logFile;
    readonly object logLock = new object();
    public void Log(string line)
    {
        if (line == null) return;
        if (cli != null) cli.WriteLine(line);
        else if (Logged != null) Logged(line);
        // setup.log next to the setup, for reports.
        lock (logLock) try
        {
            if (logFile == null) logFile = new StreamWriter(Path.Combine(Here, "setup.log"), true) { AutoFlush = true };
            logFile.WriteLine(DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss ") + line);
        }
        catch { }
    }

    // Runs a console program, its output going to the log; returns its exit code.
    int Run(string file, string args, string dir)
    {
        Log("> " + Path.GetFileName(file) + " " + args);
        var psi = new ProcessStartInfo(file, args)
        {
            UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = dir,
            RedirectStandardOutput = true, RedirectStandardError = true
        };
        using (var p = new Process { StartInfo = psi })
        {
            p.OutputDataReceived += (s, e) => Log(e.Data);
            p.ErrorDataReceived += (s, e) => Log(e.Data);
            p.Start();
            p.BeginOutputReadLine(); p.BeginErrorReadLine();
            p.WaitForExit();
            return p.ExitCode;
        }
    }
    int RunScript(string script, string args)
    {
        return Run("powershell.exe", "-NoProfile -ExecutionPolicy Bypass -File \"" + script + "\" " + args, Root);
    }
    // Runs a program as administrator (Windows asks); returns its exit code, or -1 if refused.
    int RunElevated(string file, string args)
    {
        Log("> " + Path.GetFileName(file) + " " + args + "   (as administrator)");
        try
        {
            using (var p = Process.Start(new ProcessStartInfo(file, args) { UseShellExecute = true, Verb = "runas" }))
            {
                p.WaitForExit();
                return p.ExitCode;
            }
        }
        catch (Win32Exception) { Log("Not allowed."); return -1; }
    }
    bool Fail(string reason) { Log(reason); return false; }

    // ---- steps ----
    public bool InstallTools()
    {
        Step(0);
        LicenseDeclined = false;
        // Compilers still stop at Windows' 260 characters, and the build goes up to 150 deep.
        if (Root.Length > 90) return Fail("The install folder's path is too long: choose a shorter one, such as C:\\Games\\Mushi113.");
        Directory.CreateDirectory(Root);
        if (!ToolchainReady())
        {
            if (!(cli != null ? acceptMs : AskLicense()))
            {
                LicenseDeclined = true;
                return Fail("The build tools need Microsoft's license accepted (" + MsLicense + ").");
            }
            // The script that fetches the toolchain is built into the setup.
            string script = Path.Combine(Root, @"tools\get-toolchain.ps1");
            Directory.CreateDirectory(Path.GetDirectoryName(script));
            using (var st = typeof(Setup).Assembly.GetManifestResourceStream("get-toolchain.ps1"))
            using (var f = File.Create(script)) st.CopyTo(f);
            Log("Downloading the build tools (about 1.6 GB)...");
            Progress(0.05, "Downloading the build tools (about 1.6 GB)");
            if (RunScript(script, "-Dir \"" + Toolchain + "\" -AcceptMicrosoftLicense") != 0 || !ToolchainReady()) return false;
        }
        if (!RuntimeReady())
        {
            // Its installer needs administrator rights, which a run without a window must not ask for.
            if (cli != null) return Fail("The game needs the latest Microsoft Visual C++ runtime: install it from https://aka.ms/vc14/vc_redist.x64.exe, then set up again.");
            Log("Installing the Visual C++ runtime...");
            string redist = Path.Combine(Path.GetTempPath(), "vc_redist.x64.exe");
            try { using (var w = Web()) w.DownloadFile("https://aka.ms/vc14/vc_redist.x64.exe", redist); }
            catch (Exception e) { return Fail("Couldn't download it: " + e.Message); }
            int code = RunElevated(redist, "/install /passive /norestart");
            if (code != 0 && code != 3010 && code != 1638) return Fail("The Visual C++ runtime installer stopped (" + code + ").");
        }
        Log("Build tools are ready.");
        return true;
    }

    // disc: the disc image; only read while the chosen language's files aren't there yet.
    public bool SetUp(string disc)
    {
        var drive = new DriveInfo(Path.GetPathRoot(Root));
        if (!File.Exists(GameExe) && drive.AvailableFreeSpace < NeededBytes)
            Log("Warning: " + drive.Name + " has " + (drive.AvailableFreeSpace >> 30) + " GB free; the setup needs about 8 GB.");

        Step(1);
        Progress(0.30, "Getting the Mushi113 source");
        if (!GetSource()) return false;

        Step(2);
        Progress(0.40, "Reading your disc");
        if (!GameReady() && !GetGame(string.IsNullOrWhiteSpace(disc) ? Options.Disc : disc)) return false;

        Step(3);
        Progress(0.50, "Building the game (first time, 5 to 30 minutes)");
        Log("Building the game...");
        Directory.CreateDirectory(Path.GetDirectoryName(Marker));
        File.Delete(Marker);
        if (RunScript(Path.Combine(Repo, @"setup\build.ps1"), "-Language " + Language + " -Root \"" + Root + "\"") != 0 || !File.Exists(GameExe)) return false;
        File.WriteAllText(Marker, LocalHead() ?? Version);
        SaveOptions();
        Log("Ready: press Play.");
        return true;
    }

    bool GetSource()
    {
        if (InRepo) return true;
        string git = Path.Combine(Toolchain, @"git\cmd\git.exe");
        string from = Environment.GetEnvironmentVariable("MUSHI113_SOURCE") ?? "https://github.com/" + Project + ".git";  // for trying a change before it is out
        if (cli != null) return GetReleaseSource(git, from);
        if (!SourceReady())
        {
            if (Directory.Exists(Repo) && Directory.EnumerateFileSystemEntries(Repo).Any())
                return Fail(Repo + " exists but isn't the Mushi113 source. Move it away or pick another folder.");
            Log("Downloading the Mushi113 source...");
            return Run(git, "clone --depth 1 \"" + from + "\" \"" + Repo + "\"", Root) == 0;
        }
        Log("Updating the source...");
        if (Run(git, "-C \"" + Repo + "\" pull --ff-only", Root) != 0) Log("Couldn't update the source; building the one there.");
        return true;
    }

    // Without the window: the source of this very release, so the build matches it. A run can be stopped at
    // any moment, so what one leaves behind must not stop the next.
    bool GetReleaseSource(string git, string from)
    {
        string tag = "setup-v" + Version, part = Repo + ".part";
        Log("Getting the source of " + tag + "...");
        if (SourceReady())
        {
            foreach (var left in Directory.GetFiles(Path.Combine(Repo, ".git"), "*.lock")) File.Delete(left);
            return Run(git, "-C \"" + Repo + "\" fetch --depth 1 origin " + tag, Root) == 0 && Run(git, "-C \"" + Repo + "\" checkout --force FETCH_HEAD", Root) == 0
                || Fail("Couldn't get the source of " + tag + ". Check the connection and try again.");
        }
        if (Directory.Exists(Repo) && Directory.EnumerateFileSystemEntries(Repo).Any())
            return Fail(Repo + " exists but isn't the Mushi113 source. Move it away or pick another folder.");
        if (Directory.Exists(part))
        {
            foreach (var f in Directory.GetFiles(part, "*", SearchOption.AllDirectories)) File.SetAttributes(f, FileAttributes.Normal);  // Git's own are read-only
            Directory.Delete(part, true);
        }
        if (Run(git, "clone --depth 1 --branch " + tag + " \"" + from + "\" \"" + part + "\"", Root) != 0) return Fail("Couldn't get the source of " + tag + ". Check the connection and try again.");
        if (Directory.Exists(Repo)) Directory.Delete(Repo);
        Directory.Move(part, Repo);
        return true;
    }

    // RecompLauncher asks for the disc again, with the reason.
    bool WrongDisc(string reason)
    {
        Log(reason);
        if (cli != null) cli.WriteLine("wrong-input game " + reason);
        return false;
    }

    // Disc image (either language) to <root>\disc\<language>.iso and its files next to it.
    bool GetGame(string disc)
    {
        if (string.IsNullOrWhiteSpace(disc) || !File.Exists(disc)) return WrongDisc("Choose your disc image first.");
        string cue = disc;
        if (disc.EndsWith(".cue", StringComparison.OrdinalIgnoreCase))
        {
            var name = Regex.Match(File.ReadAllText(disc), "FILE\\s+\"([^\"]+)\"");
            if (name.Success) disc = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(disc)), name.Groups[1].Value);
            if (!name.Success || !File.Exists(disc)) return WrongDisc("The .bin file of " + Path.GetFileName(cue) + " isn't next to it.");
        }
        long size = new FileInfo(disc).Length;
        const string Wanted = "The setup needs an image of SLPS-20488 (Simple 2000 Series Vol. 113: The Tairyou Jigoku), 279,859,776 bytes, CRC-32 62F40224, or the same with the English translation v1.00.";
        if (size != BinSize && size != IsoSize) return WrongDisc("This isn't a supported disc image. " + Wanted);
        Log("Checking " + Path.GetFileName(disc) + "...");
        uint crc;
        using (var f = File.OpenRead(disc)) crc = Crc.Copy(f, null, 1, 0, 1);
        Log("CRC-32 " + crc.ToString("X8"));
        bool japanese = crc == JapaneseBin || crc == JapaneseIso, english = crc == EnglishBin || crc == EnglishIso;
        if (!japanese && !english) return WrongDisc("This image is damaged, or another version of the game. " + Wanted);
        if (english && Language == "jp") return WrongDisc("This image is already translated: Japanese needs the original one.");

        string work = Path.Combine(Root, "disc", "work"), iso = Path.Combine(work, "game.iso");
        if (Directory.Exists(work)) Directory.Delete(work, true);
        Directory.CreateDirectory(work);
        try
        {
            string image = disc;
            if (japanese && Language == "en")
            {
                if (size != BinSize) return WrongDisc("The translation needs the image as .bin, not .iso.");
                image = Translate(disc, work);
                if (image == null) return false;
            }
            Log("Copying the disc...");
            // A raw sector is 2352 bytes, with the 2048 of the file system from byte 24.
            bool raw = new FileInfo(image).Length == BinSize;
            uint made;
            using (var from = File.OpenRead(image))
            using (var to = File.Create(iso)) made = raw ? Crc.Copy(from, to, 2352, 24, 2048) : Crc.Copy(from, to, 2048, 0, 2048);
            if (made != (Language == "en" ? EnglishIso : JapaneseIso)) return Fail("The copied disc came out wrong (" + made.ToString("X8") + "). Try again.");
            // Over what is there: the memory cards (mc0, mc1) are in the same folder and stay.
            Log("Extracting its files...");
            using (var f = File.OpenRead(iso)) Extract(f);
            Directory.CreateDirectory(Path.Combine(GameFolder, "mc0"));
            Directory.CreateDirectory(Path.Combine(GameFolder, "mc1"));
            File.Delete(Iso);
            File.Move(iso, Iso);
        }
        finally { try { Directory.Delete(work, true); } catch { } }
        Options.Disc = Path.GetFullPath(cue);
        SaveOptions();
        Log("Game files are in " + GameFolder + ".");
        return true;
    }

    // Applies the translation's own patch to the original image; returns the translated one, or null.
    string Translate(string disc, string work)
    {
        Log("Downloading the English translation by Mugi, NCDyson and Bunkai (" + TranslationPage + ")...");
        string rar = Path.Combine(work, "translation.rar"), result = Path.Combine(work, "english.bin");
        try { using (var w = Web()) w.DownloadFile(TranslationUrl, rar); }
        catch (Exception e) { Log("Couldn't download it: " + e.Message); return null; }
        using (var sha = SHA256.Create()) using (var f = File.OpenRead(rar))
            if (BitConverter.ToString(sha.ComputeHash(f)).Replace("-", "") != TranslationSha256) { Log("The translation's file isn't the expected one."); return null; }
        const string OneInstead = " Patch the image yourself with the translation from " + TranslationPage + " and choose the patched .bin here.";
        // Windows' own tar unpacks .rar too.
        if (Run(Path.Combine(Environment.SystemDirectory, "tar.exe"), "-xf translation.rar " + TranslationPatch, work) != 0) { Log("Windows couldn't unpack the translation." + OneInstead); return null; }
        Log("Translating the disc...");
        try
        {
            using (var from = File.OpenRead(disc)) using (var to = File.Create(result))
                Vcdiff.Apply(from, File.ReadAllBytes(Path.Combine(work, TranslationPatch)), to);
        }
        catch (Exception e) { Log("The translation didn't apply (" + e.Message + ")." + OneInstead); return null; }
        using (var f = File.OpenRead(result))
            if (Crc.Copy(f, null, 1, 0, 1) != EnglishBin) { Log("The translated disc came out wrong." + OneInstead); return null; }
        return result;
    }

    // ---- ISO 9660 ----
    void Extract(FileStream iso)
    {
        byte[] root = Read(iso, 16, 2048);
        ExtractFolder(iso, BitConverter.ToInt32(root, 156 + 2), BitConverter.ToInt32(root, 156 + 10), GameFolder);
    }
    static byte[] Read(FileStream iso, int sector, int size)
    {
        var b = new byte[size];
        iso.Position = sector * 2048L;
        for (int at = 0, n; at < size; at += n) if ((n = iso.Read(b, at, size - at)) == 0) throw new EndOfStreamException("The disc image ends early.");
        return b;
    }
    static void ExtractFolder(FileStream iso, int sector, int size, string to)
    {
        Directory.CreateDirectory(to);
        byte[] list = Read(iso, sector, size);
        for (int i = 0; i < size;)
        {
            int length = list[i];
            if (length == 0) { i = (i / 2048 + 1) * 2048; continue; }  // entries don't cross sectors
            string name = Encoding.ASCII.GetString(list, i + 33, list[i + 32]).Split(';')[0];
            int at = BitConverter.ToInt32(list, i + 2), bytes = BitConverter.ToInt32(list, i + 10);
            if (name != "\0" && name != "\x01")
            {
                string path = Path.Combine(to, name);
                if ((list[i + 25] & 2) != 0) ExtractFolder(iso, at, bytes, path);
                else File.WriteAllBytes(path, Read(iso, at, bytes));
            }
            i += length;
        }
    }

    // ---- playing ----
    // Starts the game with the options; null if it isn't built.
    public Process Play()
    {
        if (!Built()) { Log("The game isn't built yet: run the setup first."); return null; }
        SaveOptions();
        // The game finds its files by the folder it starts in, so its path never matters.
        var psi = new ProcessStartInfo(GameExe, Elf)
        {
            UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = GameFolder,
            RedirectStandardOutput = true, RedirectStandardError = true
        };
        psi.EnvironmentVariables["PS2X_CD_IMAGE"] = @"..\" + Language + ".iso";
        // Only the graphics card draws widescreen: at the PS2's resolution that is 1, not 0.
        psi.EnvironmentVariables["PS2X_GS_SCALE"] = (Options.Widescreen ? Math.Max(Options.Scale, 1) : Options.Scale).ToString();
        psi.EnvironmentVariables["PS2X_WIDESCREEN"] = Options.Widescreen ? "1" : "0";
        psi.EnvironmentVariables["PS2X_FULLSCREEN"] = Options.Fullscreen ? "1" : "0";
        psi.EnvironmentVariables["PS2X_WINDOW_TITLE"] = "Mushi113";
        // Its messages go to game.log, for reports: only the last run's.
        var log = TextWriter.Synchronized(new StreamWriter(Path.Combine(Root, "game.log"), false) { AutoFlush = true });
        var p = new Process { StartInfo = psi };
        p.OutputDataReceived += (s, e) => { if (e.Data != null) log.WriteLine(e.Data); };
        p.ErrorDataReceived += (s, e) => { if (e.Data != null) log.WriteLine(e.Data); };
        p.Start();
        p.BeginOutputReadLine(); p.BeginErrorReadLine();
        return p;
    }
    public void OpenSaves() { Process.Start("explorer.exe", "\"" + Path.Combine(GameFolder, "mc0") + "\""); }

    // A desktop shortcut that starts the game without this window.
    public void MakeShortcut()
    {
        string link = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "Mushi113.lnk");
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic s = shell.CreateShortcut(link);
        s.TargetPath = System.Reflection.Assembly.GetExecutingAssembly().Location;
        s.Arguments = InRepo ? "--play" : "--play --root=\"" + Root + "\"";
        s.WorkingDirectory = Here;
        s.Save();
        Log("Shortcut made on the desktop.");
    }
}

static class Crc
{
    static readonly uint[] table = Enumerable.Range(0, 256).Select(n =>
    {
        uint c = (uint)n;
        for (int k = 0; k < 8; k++) c = (c & 1) != 0 ? 0xEDB88320 ^ (c >> 1) : c >> 1;
        return c;
    }).ToArray();

    // Copies `take` bytes from byte `skip` of every `sector` bytes (to: null only reads); returns the copy's CRC-32.
    public static uint Copy(Stream from, Stream to, int sector, int skip, int take)
    {
        var b = new byte[sector == 1 ? 1 << 20 : sector * 512];
        uint c = 0xFFFFFFFF;
        for (;;)
        {
            int n = 0, r;
            while (n < b.Length && (r = from.Read(b, n, b.Length - n)) > 0) n += r;
            if (n == 0) return ~c;
            if (sector == 1) { for (int i = 0; i < n; i++) c = table[(c ^ b[i]) & 0xFF] ^ (c >> 8); if (to != null) to.Write(b, 0, n); continue; }
            for (int s = 0; s + sector <= n; s += sector)
            {
                for (int i = s + skip; i < s + skip + take; i++) c = table[(c ^ b[i]) & 0xFF] ^ (c >> 8);
                if (to != null) to.Write(b, s + skip, take);
            }
        }
    }
}

// Applies an xdelta3 patch: VCDIFF, RFC 3284, with its standard code table. The setup has no other program to run for it.
// Limitation: no secondary compression, which the translation's patch doesn't use.
static class Vcdiff
{
    // Each code is up to two instructions: kind (0 none, 1 add, 2 run, 3 + address mode copy) and size (0: it follows).
    static readonly int[][] codes = Codes().ToArray();
    static IEnumerable<int[]> Codes()
    {
        yield return new[] { 2, 0, 0, 0 };
        for (int size = 0; size <= 17; size++) yield return new[] { 1, size, 0, 0 };
        for (int mode = 0; mode < 9; mode++)
            for (int size = 3; size <= 18; size++) yield return new[] { 3 + mode, size == 3 ? 0 : size, 0, 0 };
        for (int mode = 0; mode < 9; mode++)
            for (int add = 1; add <= 4; add++)
                for (int size = 4; size <= (mode < 6 ? 6 : 4); size++) yield return new[] { 1, add, 3 + mode, size };
        for (int mode = 0; mode < 9; mode++) yield return new[] { 3 + mode, 4, 1, 1 };
    }

    static int Number(byte[] b, ref int at)
    {
        int n = 0;
        for (;;)
        {
            int c = b[at++];
            n = checked(n * 128 + (c & 127));
            if (c < 128) return n;
        }
    }

    public static void Apply(Stream source, byte[] patch, Stream target)
    {
        int at = 5;
        if (patch.Length < at || patch[0] != 0xD6 || patch[1] != 0xC3 || patch[2] != 0xC4 || (patch[4] & 3) != 0) throw new InvalidDataException("not a supported patch");
        if ((patch[4] & 4) != 0) { int skip = Number(patch, ref at); at += skip; }
        while (at < patch.Length)
        {
            int kind = patch[at++], from = 0;
            if ((kind & 2) != 0) throw new InvalidDataException("not a supported patch");
            if ((kind & 1) != 0) { from = Number(patch, ref at); source.Position = Number(patch, ref at); }
            Number(patch, ref at);  // the length of the rest
            int size = Number(patch, ref at);
            if (patch[at++] != 0) throw new InvalidDataException("not a supported patch");
            int dataSize = Number(patch, ref at), codeSize = Number(patch, ref at), addressSize = Number(patch, ref at);
            if ((kind & 4) != 0) at += 4;  // a checksum: the whole image's is checked afterwards
            int data = at, code = data + dataSize, codeEnd = code + codeSize, address = codeEnd;
            at = address + addressSize;

            // The part of the source this window copies from, then the window itself.
            var all = new byte[checked(from + size)];
            for (int got = 0, n; got < from; got += n) if ((n = source.Read(all, got, from - got)) == 0) throw new EndOfStreamException();
            int to = from, next = 0;
            var near = new int[4];
            var same = new int[768];
            while (code < codeEnd)
            {
                int[] c = codes[patch[code++]];
                for (int k = 0; k < 4 && c[k] != 0; k += 2)
                {
                    int count = c[k + 1] != 0 ? c[k + 1] : Number(patch, ref code), mode = c[k] - 3;
                    if (mode == -2) { Array.Copy(patch, data, all, to, count); data += count; to += count; }
                    else if (mode == -1) { for (byte b = patch[data++]; count > 0; count--) all[to++] = b; }
                    else
                    {
                        int a = mode >= 6 ? same[(mode - 6) * 256 + patch[address++]] : Number(patch, ref address);
                        if (mode == 1) a = to - a;
                        else if (mode >= 2 && mode < 6) a += near[mode - 2];
                        near[next] = a; next = (next + 1) % 4;
                        same[a % 768] = a;
                        for (; count > 0; count--) all[to++] = all[a++];  // may overlap what it writes
                    }
                }
            }
            if (to != all.Length) throw new InvalidDataException("damaged patch");
            target.Write(all, from, size);
        }
    }
}
