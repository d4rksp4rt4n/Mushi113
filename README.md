# Mushi113
<img width="2000" height="600" alt="banner" src="https://github.com/user-attachments/assets/ea2ef2c8-a320-4b78-bb08-711eb1595912" />

<a href="[https://recomplauncher.com](https://recomplauncher.com/game/mushi113)"><picture><source media="(prefers-color-scheme: dark)" srcset="https://recomplauncher.com/assets/press/launcher/badge-light.svg"><img alt="Get it on RecompLauncher" src="https://recomplauncher.com/assets/press/launcher/badge-dark.svg" height="48"></picture></a>

A native PC port of the PlayStation 2 game *Simple 2000 Series Vol. 113: The Tairyou Jigoku* (SLPS-20488),
in Japanese or English, built by statically recompiling the game's program with
[PS2Recomp](https://github.com/ran-j/PS2Recomp). *Mushi* is Japanese for "bug"; you will see why.

This repository holds only the port's own code. It contains no game code or data: you need your own
disc. The C++ made from the game's program is a translation of the game, so the setup makes it on your
PC and git ignores it. Never commit or share it, the built game, or anything from the disc.

## What the port adds

- **Higher resolution:** the 3D scenes drawn at 2x to 6x the PS2's resolution, on the graphics card.
- **Widescreen**, if you turn it on: the 3D scenes show more at the sides, while menus and text keep their 4:3 shape.
- **60 frames a second** in the scenes measured so far, crowds of insects included.
- **Full screen or a window**, with F11 to switch while playing.
- **Keyboard or gamepad.**
- **English or Japanese:** the setup downloads the fan translation from its authors' page and applies it to your disc.

## Requirements

- Windows 10 or 11, 64-bit, and a graphics card with OpenGL 3.3.
- About 8 GB of free space, and 2 GB of downloads the first time.
- An image of your own disc:

| | |
|---|---|
| Game | SLPS-20488, [disc 91141 on redump](https://redump.info/disc/91141) |
| Format | `.bin` or `.cue` (Japanese only: also `.iso`) |
| Size | 279,859,776 bytes |
| CRC-32 | `62F40224` (original) or `37A00CAE` (already translated, v1.00) |

## Setup

1. Download `Mushi113Setup` from the [releases](https://github.com/d4rksp4rt4n/Mushi113/releases), unpack it
   into an empty folder with a short path, such as `C:\Games\Mushi113`, and start it. It isn't signed, so
   Windows may warn about it the first time.
2. Choose your disc image and the language, then press **SET UP**. It asks you to accept Microsoft's license
   for the C++ libraries, then downloads the build tools, this source and the translation, reads your disc
   and builds the game. The first time takes 5 to 30 minutes, depending on your PC and connection.
3. Press **PLAY**. The Settings tab has the resolution, widescreen and full screen.

Nothing is installed outside that folder except Microsoft's Visual C++ runtime, if yours is older than the game needs.

**Updating:** the setup says when there is a new version; *Update and build again* gets it. Your saves stay.

**Saves** are in `disc\en\mc0` and `disc\jp\mc0`: each language has its own memory cards.

**If something goes wrong**, open an [issue](https://github.com/d4rksp4rt4n/Mushi113/issues) with `setup.log` (setting up)
or `game.log` (playing). Both name folders on your PC, so look through them first.

### With RecompLauncher

[RecompLauncher](https://recomplauncher.com) runs the same setup without its window
(`Mushi113Setup.exe --prepare`): pick your disc image, tick Microsoft's license for the build tools, and
"Play in Japanese" if you don't want the translation. It builds the source of that release (its `setup-v`
tag), and its settings are the ones above. It needs the
[Visual C++ runtime](https://aka.ms/vc14/vc_redist.x64.exe) installed first, since its installer asks for
administrator rights. Windows only: the build uses PowerShell and Windows tools.

## Controls

| PlayStation 2 | Keyboard |
|---|---|
| Left stick (walk) | W A S D |
| D-pad (up: quick inventory) | Arrow keys |
| Circle (confirm) | C |
| Cross (back) | X or Space |
| Square / Triangle | Z / V |
| L1 / R1 | Q / E |
| L2 / R2 | Left Shift / Right Shift |
| Start / Select | Enter / Tab |
| Quit | Esc |

A gamepad has the buttons in the PlayStation's places.

## What has been tested

- **English:** played from start to finish, in widescreen at 3x.
- **Japanese:** the start of the game, a crowd of insects and saving. Reports are welcome.

## Build by hand

The setup only runs these. With the disc's files in `<root>\disc\en` (or `jp`), next to `en.iso` (2048-byte sectors):

```powershell
setup\get-toolchain.ps1 -Dir <root>\tools\toolchain -AcceptMicrosoftLicense
setup\build.ps1 -Language en -Root <root>
```

`setup\build.bat` builds the setup itself with the C# compiler that comes with Windows.

| Folder | |
|---|---|
| `game/` | What the recompiler needs to know about each version of the game: settings and function addresses |
| `setup/` | The setup program and the build scripts |
| `ps2xRecomp/`, `ps2xRuntime/` | PS2Recomp, with this port's changes: graphics, sound, memory cards, speed |

[PS2RECOMP.md](PS2RECOMP.md) is PS2Recomp's own README. The git history has every change made since the fork.

## Credits

- [PS2Recomp](https://github.com/ran-j/PS2Recomp) by ran-j and its contributors, which this is a fork of.
- The English translation: Mugi, NCDyson (hacking) and Bunkai (translation), from
  [patches_release](https://github.com/tehmugi/patches_release). It is theirs; the setup downloads it from there.
- [PCSX2](https://pcsx2.net), the reference for how the console behaves.
- The game: Tamsoft, published by D3 Publisher. This project has no connection with either.

## License

GNU GPL v3, as PS2Recomp: see [LICENSE](LICENSE). The game and its translation are not covered by it.
