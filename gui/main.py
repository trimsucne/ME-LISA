import tkinter as tk
from tkinter import ttk, filedialog as tkf
from tkinterdnd2 import TkinterDnD as td, DND_FILES
from pathlib import Path
from collections.abc import Callable
import customtkinter as ctk

from .TrainingTab import TrainingTab
from .GenerateTab import GenerateTab

class MainApp(ctk.CTk, td.DnDWrapper):
    def __init__(self):
        super().__init__()
        self.title("ME - LISA")
        self.minsize(700,500)
        self.TkdndVersion = td._require(self)
        
        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")
        
        nb = ttk.Notebook(self)
        train = TrainingTab(nb)
        gen = GenerateTab(nb)
        
        nb.add(train, text="Entrenamiento")
        nb.add(gen, text="Generación")
        nb.pack(expand=True, fill="both")
        

if __name__ == "__main__":
    app = MainApp()
    app.mainloop()