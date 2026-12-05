"""The black-and-white look shared by every page."""
import tkinter as tk

BG, FG, MUTED = "white", "black", "#555555"
FONT, SMALL, BIG = ("Segoe UI", 11), ("Segoe UI", 9), ("Segoe UI", 20, "bold")
BOLD = ("Segoe UI", 10, "bold")


def button(parent, text, command, primary=False):
    return tk.Button(parent, text=text, command=command, font=FONT, relief="solid", bd=1, padx=14, pady=4, cursor="hand2",
                     bg=FG if primary else BG, fg=BG if primary else FG, activebackground="#333333" if primary else "#eeeeee",
                     activeforeground=BG if primary else FG, disabledforeground="#999999", highlightthickness=0)


def label(parent, text, font=FONT, fg=FG, **kw):
    return tk.Label(parent, text=text, font=font, bg=BG, fg=fg, anchor="w", justify="left", **kw)


def textbox(parent, height, fg=FG, readonly=True):
    frame = tk.Frame(parent, bg=FG, padx=1, pady=1)
    bar = tk.Scrollbar(frame, orient="vertical")
    t = tk.Text(frame, height=height, wrap="word", font=FONT, bg=BG, fg=fg, relief="flat", padx=8, pady=6, yscrollcommand=bar.set, insertbackground=FG,
                selectbackground=FG, selectforeground=BG)
    bar.config(command=t.yview)
    bar.pack(side="right", fill="y")
    t.pack(side="left", fill="both", expand=True)
    if readonly:
        t.config(state="disabled")
    return frame, t


def put(t: tk.Text, content: str):
    t.config(state="normal")
    t.delete("1.0", "end")
    t.insert("1.0", content)
    t.see("end")
    t.config(state="disabled")


def row(parent, pady=(8, 0)):
    f = tk.Frame(parent, bg=BG)
    f.pack(fill="x", pady=pady)
    return f


def entry(parent, var, width=36, show=None):
    return tk.Entry(parent, textvariable=var, font=FONT, width=width, relief="solid", bd=1, bg=BG, fg=FG, insertbackground=FG, show=show or "")


def menu(parent, var, options, command=None):
    m = tk.OptionMenu(parent, var, *options, command=command)
    m.config(font=SMALL, bg=BG, fg=FG, relief="solid", bd=1, highlightthickness=0, activebackground="#eeeeee")
    return m


def radio(parent, text, var, value, command=None):
    return tk.Radiobutton(parent, text=text, value=value, variable=var, command=command, font=FONT, bg=BG, fg=FG, activebackground=BG, selectcolor=BG, highlightthickness=0)


def check(parent, text, var, command=None):
    return tk.Checkbutton(parent, text=text, variable=var, command=command, font=FONT, bg=BG, fg=FG, activebackground=BG, selectcolor=BG, highlightthickness=0)
