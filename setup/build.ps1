# Builds the game for one language, from the files of the disc in <Root>\disc\<Language>:
#   <Root>\generated\<Language>  the game's program translated to C++ (stays on this PC: it is the game's code)
#   <Root>\build\<Language>      the build; the game is ps2xRuntime\Release\ps2EntryRunner.exe in it
# Needs the tools of get-toolchain.ps1 in <Root>\tools\toolchain. The setup runs this; it also works by hand.
param([ValidateSet('en', 'jp')][string]$Language = 'en', [Parameter(Mandatory)][string]$Root)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot
$Root = [IO.Path]::GetFullPath($Root).TrimEnd('\')
$tc = "$Root\tools\toolchain"
$build = "$Root\build\$Language"
$generated = "$Root\generated\$Language"
$elf = "$Root\disc\$Language\SLPS_204.88"
if (-not (Test-Path $elf)) { throw "The game files are missing: $elf" }
if (-not (Test-Path "$tc\msvc\.done")) { throw "The build tools are missing: run get-toolchain.ps1 first." }

# Only the toolchain and Windows, so that nothing from a Visual Studio or a CMake on this PC gets in.
$vc = (Get-ChildItem "$tc\msvc\VC\Tools\MSVC")[0].FullName
$kit = "$tc\msvc\Windows Kits\10"
$sdk = (Get-ChildItem "$kit\Include")[0].Name
$env:INCLUDE = "$vc\include;" + (('ucrt', 'shared', 'um', 'winrt' | ForEach-Object { "$kit\Include\$sdk\$_" }) -join ';')
$env:LIB = "$vc\lib\x86_64;$kit\Lib\$sdk\ucrt\x86_64;$kit\Lib\$sdk\um\x86_64"
$env:PATH = "$tc\llvm\bin;$tc\ninja;$tc\cmake\bin;$tc\git\cmd;$env:SystemRoot\System32;$env:SystemRoot;$env:SystemRoot\System32\WindowsPowerShell\v1.0"
'CL', '_CL_', 'CC', 'CXX', 'CFLAGS', 'CXXFLAGS', 'LDFLAGS' | ForEach-Object { Remove-Item "env:$_" -ErrorAction SilentlyContinue }

# Some files take over 1 GB to compile: fewer at once on a PC with little memory.
$ram = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB
$jobs = [Math]::Max(1, [Math]::Min([Environment]::ProcessorCount, [Math]::Floor($ram / 1.5)))

function Invoke-Tool([string]$what) {
  # stderr is only text here: errors show in the exit code.
  $ErrorActionPreference = 'Continue'
  & $args[0] @($args[1]) 2>&1 | ForEach-Object { "$_" } | Out-Host
  if ($LASTEXITCODE) { throw "$what failed ($LASTEXITCODE)." }
}
function Invoke-Configure {
  Invoke-Tool 'Configuring the build' cmake @('-S', $repo, '-B', $build, '-G', 'Ninja Multi-Config', "-DCMAKE_TOOLCHAIN_FILE=$PSScriptRoot\clang.cmake",
    '-DCMAKE_POLICY_VERSION_MINIMUM=3.5', "-DPS2X_GENERATED_DIR=$($generated.Replace('\', '/'))", '-DPS2X_BUILD_ANALYZER=OFF', '-DPS2X_BUILD_STUDIO=OFF',
    '-DPS2X_BUILD_TEST=OFF', '-DPS2X_ENABLE_DEBUG_UI=OFF', '-DPS2X_ENABLE_RUNTIME_LOGS=OFF', '-DPS2X_ENABLE_AGRESSIVE_LOGS=OFF', '-Wno-dev')
}
function Invoke-Build { Invoke-Tool 'Building' cmake (@('--build', $build, '--config', 'Release', '--parallel', $jobs, '--target') + $args) }

New-Item -ItemType Directory -Force $generated | Out-Null
Write-Host 'Building the recompiler...'
Invoke-Configure
Invoke-Build ps2_recomp vu1gen

Write-Host 'Translating the game...'
$new = "$generated.new"
if (Test-Path $new) { Remove-Item -Recurse -Force $new }
New-Item -ItemType Directory $new | Out-Null
# Paths relative to <Root>, so that they work whatever its name.
Push-Location $Root
try {
  $config = [IO.File]::ReadAllText("$repo\game\$Language\config.toml").Replace('@INPUT@', "disc/$Language/SLPS_204.88").
    Replace('@OUTPUT@', "generated/$Language.new").Replace('@FUNCTIONS@', "generated/$Language.new/functions.csv")
  Copy-Item "$repo\game\$Language\functions.csv" "$new\functions.csv"
  [IO.File]::WriteAllText("$new\config.toml", $config)
  & "$build\ps2xRecomp\Release\ps2_recomp.exe" "generated/$Language.new/config.toml" > "$generated.log"
  if ($LASTEXITCODE) { throw "Translating the game failed ($LASTEXITCODE): see $generated.log" }
  # The addresses where the game starts its VU1 programs.
  Invoke-Tool 'Translating the VU1 programs' "$build\ps2xRuntime\Release\vu1gen.exe" @("disc/$Language/SLPS_204.88", "generated/$Language.new/vu1_compiled.cpp",
    '1e68', '0', '220', '508', '1b98', '1910', '16b0', '14f0', '20', '180', '1218')
} finally { Pop-Location }

# Moves over only what changed, so that an update compiles only that.
Add-Type -TypeDefinition @'
using System.IO; using System.Linq;
public static class Sync {
  static bool Same(string a, string b) {
    return File.Exists(b) && new FileInfo(a).Length == new FileInfo(b).Length && File.ReadAllBytes(a).SequenceEqual(File.ReadAllBytes(b));
  }
  public static int Run(string from, string to) {
    int changed = 0;
    foreach (var f in Directory.GetFiles(to)) if (!File.Exists(Path.Combine(from, Path.GetFileName(f)))) { File.Delete(f); changed++; }
    foreach (var f in Directory.GetFiles(from)) {
      string t = Path.Combine(to, Path.GetFileName(f));
      if (Same(f, t)) continue;
      File.Delete(t); File.Move(f, t); File.SetLastWriteTimeUtc(t, System.DateTime.UtcNow); changed++;
    }
    return changed;
  }
}
'@
Write-Host "$([Sync]::Run($new, $generated)) files of game code are new or changed."
Remove-Item -Recurse -Force $new

Write-Host "Building the game ($jobs files at a time)..."
Invoke-Configure
Invoke-Build ps2EntryRunner
Write-Host 'The game is built.'
