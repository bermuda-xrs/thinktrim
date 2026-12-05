# ThinkTrim desktop app

**Install it:** run `ThinkTrim-Setup.exe` (current user only, no administrator rights; uninstall from Windows' app list).\
**On the developer laptop:** double-click **ThinkTrim** on the desktop (or `C:\thinktrim\dist\ThinkTrim\ThinkTrim.exe`).

| tab | what you can do |
|---|---|
| Ask | Use the built-in Qwen3-0.6B (full, limited or no thinking; compare all three), or a prepared edition (preset, compare with the unchanged model, report card, ratings for Endless). |
| Computer | Choose this computer or your own rented cloud GPU, and set up the engine there. |
| Prepare | Pick a model (Qwen) and an edition, see an estimate, start, pause, continue; then use it. |
| Endless | Off by default. Set the allowed hours; update now; go back to the original. |
| Experiment | Developer only: shown when started with `--home <folder>` (or `THINKTRIM_HOME`). |
| About | What the editions are. |

## Editions
| edition | how it works | runs on |
|---|---|---|
| Lite | one constant vector | llama.cpp, or the Python engine |
| Baked Lite, Baked | the vector written into a copy of the weights | llama.cpp, or the Python engine |
| Full Lite | nudges at paragraph breaks, stops when the answer looks settled | Python engine |
| Full | Full Lite plus a strength per question | Python engine |

## Setting up
- **This computer:** needs Python 3.11 or newer. *Set up* installs PyTorch (NVIDIA or processor), the engine and llama.cpp (Vulkan build) into the engine folder, by default `%LOCALAPPDATA%\ThinkTrim\engine`. Pick only a folder you control: the app runs programs from it.
- **Cloud GPU:** rent a Linux machine with Python 3.11+, add your SSH key there, paste `ssh -p PORT user@host`, press *Set up*. The server listens only on that machine and is reached through an SSH tunnel. Prompts go to that machine. Delete it yourself when done.
- Preparing is also a command: `thinktrim prepare --model Qwen/Qwen3-0.6B --edition full --out <folder>` (`--dry-run` for an estimate); serving: `thinktrim serve --edition <folder>/full --preset balanced`.

## Limits
- Qwen reasoning models. Maths, logic puzzles (when Reasoning Gym installs) and, if ticked, coding.
- Baked needs full precision; the 4-bit option is for the other editions on NVIDIA cards.

## Coding questions
Tick *include coding questions* (or `--coding`). Model-written programs run only in a sandbox without network and with a time limit: a Docker container (Windows: Docker Desktop; the image is built on first use) or, on Linux, `unshare`. Without one, preparation stops; nothing runs unprotected. `unshare` alone does not hide the machine's files, so use it only on a machine you can throw away. Problems come from TACO (about 300 MB).

## Ready-made packs
*Save this edition as a pack* writes one `.ttpack` file (edition, its fixed questions, the model licence; no ratings). *Load a pack* unpacks it on another computer; Lite and Baked packs then run with the app alone, Full packs need the engine. Only load packs from people you trust. Packs placed in `packs/` before building are shipped with the app. No pack has been made yet: making one means preparing an edition.

## Developer notes
- Rebuild: `.venv\Scripts\python app\build.py` (the installer needs the NSIS portable zip unpacked under `.tools/nsis`). Logs: `%LOCALAPPDATA%\ThinkTrim`.
- Moving the app to another Windows computer: copy the whole `dist\ThinkTrim` folder. Not code-signed.
- Sharing the app publicly needs the owner's approval first (D7). Licences are in the folder.
