// Self-contained, per-user Windows installer. The payload is the same ZIP offered to portable users.
using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Windows.Forms;

class RaptorSetup {
    [STAThread]
    static int Main(string[] args) {
        bool quiet = Array.Exists(args, a => a.Equals("/quiet", StringComparison.OrdinalIgnoreCase));
        string dest = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Programs\RaptorLLM");
        string temp = Path.Combine(Path.GetTempPath(), "RaptorSetup-" + Guid.NewGuid().ToString("N"));
        const string title = "RaptorLLM Engine for Windows";
        try {
            foreach (string a in args)
                if (a.StartsWith("/dir=", StringComparison.OrdinalIgnoreCase)) dest = Path.GetFullPath(a.Substring(5));
            if (!Environment.Is64BitOperatingSystem) throw new Exception("Windows x64 is required.");
            if (!quiet && MessageBox.Show("Install RaptorLLM Engine, Raptor Drive and the updater for this user?\n\n" +
                dest + "\n\nClose any running copies first. Your GGUFs and settings stay in place.",
                title, MessageBoxButtons.OKCancel, MessageBoxIcon.Information) != DialogResult.OK) return 2;
            Directory.CreateDirectory(temp);
            using (Stream input = Assembly.GetExecutingAssembly().GetManifestResourceStream("payload.zip"))
            using (var archive = new ZipArchive(input, ZipArchiveMode.Read)) archive.ExtractToDirectory(temp);
            string ps = Path.Combine(Environment.SystemDirectory, @"WindowsPowerShell\v1.0\powershell.exe");
            var start = new ProcessStartInfo(ps, "-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"" +
                Path.Combine(temp, "install.ps1") + "\" -Destination \"" + dest.TrimEnd('\\') + "\"" + (quiet ? " -NoShortcuts" : ""));
            start.UseShellExecute = false;
            start.CreateNoWindow = true;
            start.RedirectStandardError = true;
            using (var process = Process.Start(start)) {
                string message = process.StandardError.ReadToEnd();
                process.WaitForExit();
                if (process.ExitCode != 0) throw new Exception(message);
            }
            if (!quiet && MessageBox.Show("Installation complete. Find RaptorLLM and Update RaptorLLM in Start.\n\nOpen RaptorLLM now?",
                title, MessageBoxButtons.YesNo, MessageBoxIcon.Information) == DialogResult.Yes)
                Process.Start(Path.Combine(dest, "RaptorLLM.exe"));
            return 0;
        } catch (Exception e) {
            if (!quiet) MessageBox.Show(e.Message, title, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        } finally {
            if (Directory.Exists(temp)) {
                try { Directory.Delete(temp, true); } catch (IOException) {} catch (UnauthorizedAccessException) {}
            }
        }
    }
}
