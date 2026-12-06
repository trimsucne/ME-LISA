from tkinter import ttk
from tkinterdnd2 import TkinterDnD as td
import customtkinter as ctk

from .TrainingTab import TrainingTab
from .GenerateTab import GenerateTab


class MainApp(ctk.CTk, td.DnDWrapper):
    def __init__(self):
        super().__init__()
        self.title("ME - LISA")
        self.minsize(700, 500)
        self.TkdndVersion = td._require(self)

        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")

        nb = ttk.Notebook(self)
        gen = GenerateTab(nb)
        train = TrainingTab(
            nb,
            on_model_trained=gen.set_model_dir,
        )

        nb.add(train, text="Entrenamiento")
        nb.add(gen, text="Generación")
        nb.pack(expand=True, fill="both")


def main():
    app = MainApp()
    app.mainloop()


if __name__ == "__main__":
    main()
