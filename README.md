<p align="center"><img src="agent/ui/assets/kylmaro_logo.png" width="140" alt="Kylmaro AI logo"></p>

# Kylmaro AI

<p align="center"><a href="https://github.com/kylmaroclash/kylmaro-ai/releases/latest/download/KylmaroAI-Setup.exe"><img src="docs/media/download.svg" width="420" alt="Download Kylmaro AI for Windows"></a></p>
<p align="center"><a href="https://discord.gg/aDm6TVs2AU"><img src="docs/media/discord.svg" width="420" alt="Join the Kylmaro Discord"></a></p>

Climbed into the top 10 on Null's Royale and broke past the top 1,000 on Clash Royale, here is the full breakdown of how it works. The app by **Kylmaro** that plays Clash Royale battles in the MuMu emulator with six different AI models. Pick a model, press PLAY, and watch what it is thinking.

> **Use it in Training Camp, friendly battles with people who agreed, or on a private server.** Bots break Clash Royale's terms of service, and using one can get an account banned. This is a research and hobby project, with no promise of results.

## Bot play

[![Kylmaro AI playing a match on Null's Royale](docs/media/botplay.gif)](docs/media/botplay.mp4)

**[Watch it in full quality](docs/media/botplay.mp4)** (21 seconds). Kylmaro-PlanC-u280 at the end of a match it won on Null's Royale, a private server. The purple line shows each card it plays and how sure it is.

| Match history | Null's Royale Hall of Fame |
|---|---|
| <img src="docs/media/match-history.png" width="520" alt="Match history: 309 wins, 159 losses"> | <img src="docs/media/hall-of-fame.png" width="240" alt="Null's Royale Hall of Fame, rank 31"> |
| 309 wins and 159 losses (66%) on Null's Royale, all models together | Rank 31 on 18 December 2026 |

## Get it

### Before you start
- [ ] A 64-bit Windows 10 or 11 PC with about 1.5 GB free, plus room for MuMu and the game
- [ ] [MuMu Player](https://www.mumuplayer.com/) (free) with **Android 12**, screen **900x2000** and **root on**: see [Set up MuMu Player](#set-up-mumu-player)
- [ ] The right game version in MuMu. The store usually gives you the newest one, which may not work:
  - **Null's Royale 16.635**
  - **Clash Royale build 160635013**

You don't need Python, a graphics card or separate model downloads. Not sure about something? **Check setup**, right next to PLAY in the app, looks at all of this for you and says how to fix it.

### Set up MuMu Player
Three things **have to be** right, or the bot will not work: **Android 12**, a **900x2000** screen and **root on**.

1. **Install MuMu Player** from [mumuplayer.com](https://www.mumuplayer.com/). If it will not start or is very slow, [turn on virtualization (VT)](https://www.mumuplayer.com/help/win/enable-vt.html) in your PC's BIOS.
2. **Use an Android 12 device.** Open **Multi-instance** (its desktop shortcut, or the toolbox at the top right of MuMu). If your device is not Android 12, create a new one and pick **Android 12**.
3. **Set the screen to 900x2000.** Start that device, open the menu at the top right, then **Settings > Display**. Under resolution choose **Custom** and type width **900**, height **2000**, DPI **320**.
4. **Turn on root.** In the same settings, click on developer mode and switch on **Enable root**.
5. **Save and restart** the MuMu device. The new settings only work after a restart.
6. **Install the game.** Drag its APK file onto the MuMu window. Use the version from [Before you start](#before-you-start).
7. **Open the game** and wait for the main screen. If MuMu asks to allow root, choose **Allow**.

Then open Kylmaro AI and press **Check setup**. It tells you if any of this is not right.

### The easy way
1. Download **[KylmaroAI-Setup.exe](https://github.com/kylmaroclash/kylmaro-ai/releases/latest/download/KylmaroAI-Setup.exe)** and run it. Python, the AI libraries and all the models are inside.
2. [Set up MuMu Player](#set-up-mumu-player) and open the game in it. Then open Kylmaro AI and pick your game on the left.
3. Press **Check setup**, next to PLAY. When nothing is red, go back to Play and press **PLAY**.

After a game update the bot can stop working until Kylmaro AI is updated too.

Windows may say "unknown publisher", because the installer has no paid signature. If you don't want to trust it, use the way below.

### Common problems
Press **Check setup** first: it finds most of these by itself.

| Problem | What to do |
|---|---|
| **Windows blocks the installer** | Click **More info**, then **Run anyway**. Or use the way without an .exe below |
| **The window does not open** | Install [Microsoft Edge WebView2](https://developer.microsoft.com/microsoft-edge/webview2/) and try again |
| **MuMu is not found** | Start MuMu before Kylmaro AI. If several MuMu devices are running, Check setup shows which one has the game |
| **The bot does not see the match** | Look at the game version and root in Check setup, then restart the game and press **Prepare probe** |
| **It stopped working after a game update** | The new version is not supported yet. Look for a newer Kylmaro AI on the Releases page |
| **Cards land in the wrong place** | The MuMu screen has to be exactly 900x2000 |
| **CR-Kata does not load** | Your processor may be too old for it (it needs AVX2). Pick another model |

Still stuck? Press **Copy report** under the Check setup results, then ask on [Discord](https://discord.gg/aDm6TVs2AU) or [open an issue](https://github.com/kylmaroclash/kylmaro-ai/issues/new/choose). The report has no account or device names in it.

### If you would rather not run an .exe
1. Install [Python 3.12](https://www.python.org/downloads/) (tick "py launcher" if it asks). On this page click the green **Code** button > **Download ZIP**, and unzip it.
2. Open **[Model files](https://github.com/kylmaroclash/kylmaro-ai/releases/tag/models)**, download the models you want (or all 7) and put them in the `models` folder. They are separate because they are too big for the ZIP.
3. Run `install.bat`, then `Start Kylmaro AI.bat`. Both are short text files you can read first.

**NVIDIA card?** The installer runs the AI on the processor, which is fast enough. To use the card, take this second way and install [PyTorch with CUDA](https://pytorch.org/get-started/locally/) in `.venv`.

## Can I trust it?
- **The installer holds the same code as this page.** It is the official Python, the public packages in `requirements.txt` and these `.py` files. After installing you can open and read every one of them.
- **You can build the same installer yourself:** `python installer/build_installer.py`.
- **It only reads the game.** The reader (`probe/nulls_reader.c`, `probe/cr_reader.c`) looks at the game's memory from outside and changes nothing in it. Cards are played with normal screen taps.
- **Your matches stay on your PC,** in `agent/runs/`.
- **One part is not open source:** `tools/fast_tap/fast_tap`, the small program that does the taps. It comes from Clash AI. To run without it, set `KYLMARO_FAST_TAP=0`: taps then go through Android's own command and are a little slower.

## Models

| Model | Original creator | Best deck | How good (My opinion, and based on how I tested) |
|---|---|---|---|
| **Kylmaro-PlanC-u280** | Superbaaaaber, trained further by Kylmaro | Evo Furnace / Hero E-Wiz | Best model can only run one deck. Way better than at the bridge spam deck it was trained on, defends better than v15. This was the model that got top 10 on Nulls Royale. |
| **v15-general** | Jaasssoooonnnnn and FirstLight CR | Any deck, best with bridge spam | 2nd best/ Best generalist model (Best at most decks) |
| **PlanC-EntityV2** | Superbaaaaber | Graveyard Poison | 3rd best |
| **CR-Kata-v2** | chen-006 | Any deck | Promising, few live matches so far |
| **GolemSmash v1 / v2** | willyy5 | Golem | Good for mid-ladder |
| **RoyaleFish** | fabiospalla9-tech and RoyaleFish | Minion Giant 2.8 | Weakest here, maybe not set up perfectly. Friendly battles only |

Links and licences are in [CREDITS.md](CREDITS.md). The app shows each model's creator too.

## What is in here

| Folder | What |
|---|---|
| `agent/` | The app, the bridge between game and model, and one adapter per model |
| `models/` | The model files |
| `probe/` | The read-only game readers, with their source |
| `native_runner/`, `cr_ai/` | Game knowledge and network code the models need |
| `engine_src/` | Source of the battle engine CR-Kata uses |
| `training/` | How Kylmaro-PlanC-u280 was trained |
| `installer/` | Makes `KylmaroAI-Setup.exe` |

Run the tests: `python -m unittest discover -s agent -p "test_*.py"` with this folder and `agent` in `PYTHONPATH`.

## Licence
[MIT](LICENSE) for Kylmaro's own work. Models and borrowed parts keep their authors' licences: see [CREDITS.md](CREDITS.md).
