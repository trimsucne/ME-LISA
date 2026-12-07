from concurrent.futures import ThreadPoolExecutor
from tkinter import messagebox
from tkinter import ttk
from tkinterdnd2 import TkinterDnD as td
import customtkinter as ctk

from .TrainingTab import TrainingTab
from .GenerateTab import GenerateTab
from .EvaluationTab import EvaluationTab


class MainApp(ctk.CTk, td.DnDWrapper):
    def __init__(self):
        super().__init__()
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="me-lisa",
        )
        self._active_future = None
        self._active_task_name = None
        self._task_callbacks = None
        self.title("ME - LISA")
        self.minsize(700, 500)
        self.TkdndVersion = td._require(self)

        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")

        nb = ttk.Notebook(self)
        gen = GenerateTab(nb, submit_task=self.submit_background_task)
        evaluation = EvaluationTab(
            nb,
            on_evaluation_complete=gen.set_model_weights,
            submit_task=self.submit_background_task,
        )
        train = TrainingTab(
            nb,
            on_model_trained=lambda result: self.set_training_model(
                result,
                gen,
                evaluation,
            ),
            submit_task=self.submit_background_task,
        )

        self.training_tab = train
        self.evaluation_tab = evaluation
        self.generation_tab = gen
        nb.add(train, text="Entrenamiento")
        nb.add(evaluation, text="Evaluación")
        nb.add(gen, text="Generación")
        nb.pack(expand=True, fill="both")
        self.protocol("WM_DELETE_WINDOW", self.close)

    @staticmethod
    def set_training_model(result, generation_tab, evaluation_tab):
        generation_tab.set_model_dir(result)
        evaluation_tab.set_training_model(result)

    def submit_background_task(self, task_name, worker, on_success, on_error):
        if self._active_future is not None:
            return False
        try:
            self._active_future = self._executor.submit(worker)
        except RuntimeError as error:
            on_error(error)
            return False
        self._active_task_name = task_name
        self._task_callbacks = (on_success, on_error)
        self._set_task_busy(True)
        self.after(100, self._poll_task)
        return True

    def _poll_task(self):
        future = self._active_future
        if future is None:
            return
        if not future.done():
            self.after(100, self._poll_task)
            return

        task_name = self._active_task_name
        on_success, on_error = self._task_callbacks
        self._active_future = None
        self._active_task_name = None
        self._task_callbacks = None
        self._set_task_busy(False)
        try:
            result = future.result()
        except Exception as error:
            print(f"{task_name} failed: {error}")
            on_error(error)
        else:
            print(f"{task_name} completed")
            on_success(result)

    def _set_task_busy(self, busy):
        task_name = self._active_task_name if busy else None
        self.training_tab.set_busy(busy, task_name)
        self.evaluation_tab.set_busy(busy, task_name)
        self.generation_tab.set_busy(busy, task_name)

    def close(self):
        if self._active_future is not None:
            messagebox.showwarning(
                "Tarea en curso",
                "Espera a que termine la tarea antes de cerrar la aplicación.",
                parent=self,
            )
            return
        self._executor.shutdown(wait=True, cancel_futures=True)
        self.destroy()


def main():
    app = MainApp()
    app.mainloop()


if __name__ == "__main__":
    main()
