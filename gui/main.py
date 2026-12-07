from tkinter import ttk
from tkinterdnd2 import TkinterDnD as td
import customtkinter as ctk

from .TrainingTab import TrainingTab
from .GenerateTab import GenerateTab
from .EvaluationTab import EvaluationTab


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
        evaluation = EvaluationTab(
            nb,
            on_evaluation_complete=gen.set_model_weights,
        )
        train = TrainingTab(
            nb,
            on_model_trained=lambda result: self.set_training_model(
                result,
                gen,
                evaluation,
            ),
        )

        nb.add(train, text="Entrenamiento")
        nb.add(evaluation, text="Evaluación")
        nb.add(gen, text="Generación")
        nb.pack(expand=True, fill="both")

    @staticmethod
    def set_training_model(result, generation_tab, evaluation_tab):
        generation_tab.set_model_dir(result)
        evaluation_tab.set_training_model(result)


def main():
    app = MainApp()
    app.mainloop()


if __name__ == "__main__":
    main()
