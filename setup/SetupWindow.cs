// The setup's window: WPF on the .NET Framework that ships with Windows, laid out in SetupWindow.xaml.
// Home shows one of three things (first run, the build's steps, ready to play) above a bar with the
// one main button; Settings and Log are the other tabs. What it does is in Mushi113Setup.cs.
using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using Rectangle = System.Windows.Shapes.Rectangle;

class SetupWindow
{
    static readonly string[] Tabs = { "Home", "Settings", "Log" };
    static readonly string[] StepNames = { "Build tools", "Source", "Your disc", "Game" };
    static readonly string[] StepTimes = { "1.6 GB download", "from GitHub", "and the translation", "5 to 30 min" };
    static readonly int[] Scales = { 0, 2, 3, 4, 6 };

    readonly Setup setup;
    Window w;
    bool busy, failed, changing;
    Process game;
    volatile int step;
    DateTime started;
    string lastLine = "", updateUrl;
    readonly ConcurrentQueue<string> lines = new ConcurrentQueue<string>();  // log lines not shown yet
    readonly DispatcherTimer timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(200) };

    T Get<T>(string name) where T : class { return (T)w.FindName(name); }
    TextBlock Text(string name) { return Get<TextBlock>(name); }
    TextBox Box(string name) { return Get<TextBox>(name); }
    Button Btn(string name) { return Get<Button>(name); }
    ToggleButton Toggle(string name) { return Get<ToggleButton>(name); }
    void Visible(string name, bool visible) { Get<UIElement>(name).Visibility = visible ? Visibility.Visible : Visibility.Collapsed; }
    static Brush Brush(string hex) { return (Brush)new BrushConverter().ConvertFromString(hex); }

    public static void Run(Setup setup)
    {
        var app = new Application();
        app.DispatcherUnhandledException += (s, e) =>
        {
            setup.Log("Error: " + e.Exception.Message);
            MessageBox.Show(e.Exception.Message, "Mushi113 setup", MessageBoxButton.OK, MessageBoxImage.Error);
            e.Handled = true;
        };
        app.Run(new SetupWindow(setup).w);
    }

    SetupWindow(Setup setup)
    {
        this.setup = setup;
        using (var s = Resource("SetupWindow.xaml")) w = (Window)System.Windows.Markup.XamlReader.Load(s);
        w.Title = "Mushi113 setup " + Setup.Version;
        Text("VersionText").Text = "Setup " + Setup.Version;
        Get<Rectangle>("Art").Fill = new ImageBrush(Picture("banner.jpg")) { Stretch = Stretch.UniformToFill, AlignmentY = AlignmentY.Center };
        Get<Image>("Logo").Source = Picture("logo.png");
        Frame();
        setup.Logged = line => lines.Enqueue(line);
        setup.Step = i => step = i;
        setup.AskLicense = () => (bool)w.Dispatcher.Invoke(new Func<bool>(() => MessageBox.Show(w,
            "The build tools include Microsoft's C++ runtime libraries and Windows SDK, which are downloaded from Microsoft " +
            "and come under its license:\n\n" + Setup.MsLicense + "\n\nDo you accept it?", "Microsoft license",
            MessageBoxButton.YesNo, MessageBoxImage.Question) == MessageBoxResult.Yes));
        WireHome();
        ShowOptions();
        foreach (var n in Scales) { int scale = n; Toggle("Scale" + n).Checked += delegate { setup.Options.Scale = scale; setup.SaveOptions(); }; }
        Toggle("Widescreen").Click += delegate { setup.Options.Widescreen = Toggle("Widescreen").IsChecked == true; setup.SaveOptions(); };
        Toggle("Fullscreen").Click += delegate { setup.Options.Fullscreen = Toggle("Fullscreen").IsChecked == true; setup.SaveOptions(); };
        Toggle("NewEn").Checked += delegate { setup.Options.Language = "en"; Refresh(); };
        Toggle("NewJp").Checked += delegate { setup.Options.Language = "jp"; Refresh(); };
        timer.Tick += delegate { Flush(); };
        timer.Start();
        Refresh();
        Open("Home");
        if (!Setup.Launcher) setup.CheckUpdates((text, url) => w.Dispatcher.BeginInvoke(new Action(() => ShowUpdate(text, url))));
    }

    static Stream Resource(string name) { return typeof(SetupWindow).Assembly.GetManifestResourceStream(name); }
    static BitmapImage Picture(string name)
    {
        var b = new BitmapImage();
        using (var s = Resource(name)) { b.BeginInit(); b.CacheOption = BitmapCacheOption.OnLoad; b.StreamSource = s; b.EndInit(); }
        return b;
    }

    // ---- the window itself ----
    void Frame()
    {
        // Own title bar: drag by the banner, our minimize and close buttons.
        Get<Grid>("Hero").MouseLeftButtonDown += (o, e) => { if (e.LeftButton == MouseButtonState.Pressed) w.DragMove(); };
        Btn("Min").Click += delegate { w.WindowState = WindowState.Minimized; };
        Btn("Close").Click += delegate { w.Close(); };
        w.Closing += (s, e) =>
        {
            if (busy && MessageBox.Show(w, "The setup is still running. Quit anyway?", w.Title, MessageBoxButton.YesNo,
                                        MessageBoxImage.Warning) != MessageBoxResult.Yes) e.Cancel = true;
        };
        // A screen too small for the window at its DPI: scale the whole window down.
        double fit = Math.Min(1, Math.Min(SystemParameters.WorkArea.Width / w.Width, SystemParameters.WorkArea.Height / w.Height));
        if (fit < 1) { ((FrameworkElement)w.Content).LayoutTransform = new ScaleTransform(fit, fit); w.Width *= fit; w.Height *= fit; }
        foreach (var tab in Tabs) { string name = tab; Toggle("Tab" + name).Checked += delegate { Show(name); }; }
        Toggle("TabHome").Click += delegate { changing = false; Refresh(); };
    }
    // The banner is tall on Home and a strip on the other tabs.
    void Show(string tab)
    {
        foreach (var n in Tabs) Visible(n == "Log" ? "LogBox" : n, n == tab);
        if (tab == "Log") Box("LogBox").ScrollToEnd();
        Get<Grid>("Hero").Height = tab == "Home" ? 300 : 140;
        Get<Rectangle>("Fade").Height = tab == "Home" ? 96 : 52;
        Visible("Logo", tab == "Home");
    }
    void Open(string tab) { Toggle("Tab" + tab).IsChecked = true; }

    // Shows the lines logged since the last time, all at once: a build writes thousands.
    void Flush()
    {
        string line;
        var more = new StringBuilder();
        while (lines.TryDequeue(out line))
        {
            more.AppendLine(line);
            if (line.Trim().Length > 0) lastLine = line.Trim();
        }
        if (more.Length > 0)
        {
            var log = Box("LogBox");
            if (log.Text.Length > 400000) log.Text = log.Text.Substring(log.Text.Length - 200000);
            log.AppendText(more.ToString());
            log.ScrollToEnd();
            if (busy) Text("Activity").Text = lastLine;
            else Text("Status").Text = lastLine;
        }
        if (busy) Steps();
    }

    // ---- Home and the bar ----
    void WireHome()
    {
        var folder = Box("Folder");
        folder.Text = setup.Root;
        folder.IsReadOnly = setup.InRepo;
        folder.LostFocus += delegate { UseFolder(); };
        Btn("BrowseFolder").Click += delegate
        {
            // The file dialog, asked for a folder: .NET Framework's own folder picker is a small tree.
            var d = new Microsoft.Win32.SaveFileDialog { Title = "Folder for Mushi113", FileName = "Choose this folder", CheckPathExists = true, OverwritePrompt = false, Filter = "Folder|*.folder" };
            if (d.ShowDialog(w) == true) { folder.Text = Path.GetDirectoryName(d.FileName); UseFolder(); }
        };
        Btn("BrowseDisc").Click += delegate
        {
            var d = new Microsoft.Win32.OpenFileDialog { Filter = "Disc image (*.bin;*.cue;*.img;*.iso)|*.bin;*.cue;*.img;*.iso|All files (*.*)|*.*", Title = "Your disc image of The Tairyou Jigoku" };
            if (d.ShowDialog(w) == true) Box("Disc").Text = d.FileName;
        };
        Btn("Main").Click += delegate { if (View() == "ready") Play(); else Build(); };
        Btn("Rebuild").Click += delegate { Build(); };
        Btn("Shortcut").Click += delegate { setup.MakeShortcut(); };
        Btn("Saves").Click += delegate { setup.OpenSaves(); };
        Btn("Change").Click += delegate { changing = true; Refresh(); };
        Btn("Retry").Click += delegate { failed = false; changing = true; Refresh(); };
        Btn("ShowLog").Click += delegate { Open("Log"); };
        Btn("Update").Click += delegate { if (updateUrl != null) Process.Start(updateUrl); else if (!busy) Build(); };
    }
    void ShowUpdate(string text, string url)
    {
        updateUrl = url;
        Btn("Update").Content = text;
        Visible("Update", true);
    }
    void UseFolder()
    {
        if (busy || !setup.SetRoot(Box("Folder").Text)) return;
        Box("Folder").Text = setup.Root;
        failed = false;
        ShowOptions();
        Refresh();
    }
    void ShowOptions()
    {
        var o = setup.Options;
        Toggle(o.Language == "jp" ? "NewJp" : "NewEn").IsChecked = true;
        Toggle("Scale" + Scales.OrderBy(n => Math.Abs(n - o.Scale)).First()).IsChecked = true;
        Toggle("Fullscreen").IsChecked = o.Fullscreen;
        Toggle("Widescreen").IsChecked = o.Widescreen;
        Box("Disc").Text = o.Disc;
    }

    string View() { return busy || failed ? "build" : setup.Built() && !changing ? "ready" : "new"; }

    // Shows the state: which Home panel, what the buttons say and which of them work.
    void Refresh()
    {
        string view = View();
        Visible("HomeNew", view == "new");
        Visible("HomeBuild", view == "build");
        Visible("HomeReady", view == "ready");
        var main = Btn("Main");
        main.Content = busy ? "BUILDING\u2026" : game != null ? "PLAYING" : failed ? "TRY AGAIN" : view == "ready" ? "PLAY" : "SET UP";
        main.IsEnabled = !busy && game == null;
        Btn("Rebuild").IsEnabled = Btn("Change").IsEnabled = !busy && game == null;
        Btn("BrowseFolder").IsEnabled = !setup.InRepo;
        Visible("Retry", failed);
        Get<UIElement>("Bar").Visibility = busy ? Visibility.Visible : Visibility.Hidden;
        bool english = setup.Options.Language == "en";
        if (view == "new")
        {
            bool have = setup.GameReady();
            Box("Disc").IsEnabled = Btn("BrowseDisc").IsEnabled = !have;
            Text("DiscNote").Text = have ? "This language's game files are already in this folder."
                : english ? "The original Japanese disc as .bin or .cue: the setup downloads the English translation by Mugi, NCDyson and Bunkai and applies it. An image you already translated (v1.00) works too."
                : "The original Japanese disc as .bin, .cue or .iso.";
        }
        if (view == "build") Steps();
        Text("ReadyNote").Text = (english ? "English translation v1.00 by Mugi, NCDyson and Bunkai" : "Japanese original") + "  \u00B7  " + setup.Root;
        Text("Status").Text = busy ? "You can leave this window open and do something else." : game != null ? "The game is running." : failed ? "Stopped: see the log." : view == "ready" ? "Ready: press PLAY."
                            : setup.Built() ? "Press SET UP to build again, or Home to go back." : "Not set up yet.";
    }
    void Steps()
    {
        var steps = Get<UniformGrid>("Steps");
        steps.Children.Clear();
        int at = step;
        for (int i = 0; i < StepNames.Length; i++)
        {
            bool done = i < at, now = i == at, stopped = now && failed;
            var panel = new StackPanel { Margin = new Thickness(0, 0, 10, 0) };
            panel.Children.Add(new Border
            {
                Height = 4, CornerRadius = new CornerRadius(2), Margin = new Thickness(0, 0, 0, 8),
                Background = Brush(done ? "#6EC878" : now ? "#E0303F" : "#43302B")
            });
            panel.Children.Add(new TextBlock
            {
                Text = (done ? "\u2714  " : stopped ? "\u2716  " : "") + StepNames[i], FontFamily = new FontFamily("Segoe UI Semibold"),
                Foreground = Brush(done || now ? "#EAE4EE" : "#968E9E")
            });
            panel.Children.Add(new TextBlock
            {
                Text = done ? "done" : stopped ? "stopped" : now ? "working\u2026" : StepTimes[i], FontSize = 12,
                Foreground = Brush(stopped ? "#FF5767" : "#968E9E")
            });
            steps.Children.Add(panel);
        }
        Text("BuildHead").Text = failed ? "Setup stopped at \u201C" + StepNames[at] + "\u201D" : "Step " + (at + 1) + " of " + StepNames.Length + ": " + StepNames[at];
        if (busy) Text("Elapsed").Text = "Elapsed " + (DateTime.Now - started).ToString(@"h\:mm\:ss");
    }

    // ---- running things ----
    // SET UP, TRY AGAIN and "Update and build again": the build tools, then everything else.
    void Build()
    {
        if (busy) return;
        UseFolder();
        string disc = Box("Disc").Text.Trim().Trim('"');
        if (!setup.GameReady() && !File.Exists(disc))
        {
            failed = false; changing = true;
            Refresh(); Open("Home");
            Text("Status").Text = "Choose your disc image first.";
            Box("Disc").Focus();
            return;
        }
        changing = false;
        busy = true; failed = false; step = 0; started = DateTime.Now; lastLine = "";
        Text("Activity").Text = "";
        Visible("Update", false);
        Refresh();
        Open("Home");
        var t = new Thread(() =>
        {
            bool ok = false;
            try { ok = setup.InstallTools() && setup.SetUp(disc); }
            catch (Exception e) { setup.Log("Error: " + e.Message); }
            w.Dispatcher.BeginInvoke(new Action(() =>
            {
                Flush();
                string why = lastLine;
                busy = false;
                failed = !ok && !setup.LicenseDeclined;
                Refresh();
                if (failed) Text("Activity").Text = why;
                if (!ok) Text("Status").Text = failed ? "Stopped: see the log." : why;
            }));
        });
        t.IsBackground = true;
        t.Start();
    }

    // Out of the way while the game runs, back when it ends.
    void Play()
    {
        game = setup.Play();
        if (game == null) return;
        Refresh();
        w.WindowState = WindowState.Minimized;
        var p = game;
        var t = new Thread(() =>
        {
            p.WaitForExit();
            int code = p.ExitCode;
            w.Dispatcher.BeginInvoke(new Action(() =>
            {
                game = null;
                w.WindowState = WindowState.Normal;
                Refresh();
                if (code != 0) Text("Status").Text = "The game stopped with an error (" + code + "): see game.log in " + setup.Root + ".";
            }));
        });
        t.IsBackground = true;
        t.Start();
    }
}
