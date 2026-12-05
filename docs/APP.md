# ThinkTrim desktop app

**Open it:** double-click **ThinkTrim** on the desktop (or `C:\thinktrim\dist\ThinkTrim\ThinkTrim.exe`).

| tab | what you can do |
|---|---|
| Ask | Type a question, choose how much the AI may think (full, limited, none), press **Ask**. **Compare all three** runs each and lists time and thinking length. |
| Experiment | Start, pause and follow the ThinkTrim test run; results appear below. Only shown when the app is started with `--home C:\thinktrim` (the desktop shortcut on this laptop does that) or with `THINKTRIM_HOME` set. The app runs programs from that folder, so only name a folder you control. |
| About | What this is, and what it cannot do yet. |

- The model is Qwen3-0.6B, very small; it makes mistakes. The app does **not** contain ThinkTrim's own trimming method: it is not proven yet. Limited and no thinking are the simple methods it has to beat.
- Everything runs on the computer; questions are not sent anywhere.
- Moving to another Windows computer: copy the whole `dist\ThinkTrim` folder (about 0.9 GB). The program is not code-signed, so Windows may warn. Tried only on this laptop.
- Rebuild after changes: `.venv\Scripts\python app\build.py`.
- Sharing the app publicly needs the owner's approval first (D7); licences for llama.cpp (MIT) and Qwen3-0.6B (Apache 2.0) are in the folder.
