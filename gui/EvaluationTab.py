from io import BytesIO
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import customtkinter as ctk
from PIL import Image, ImageTk
import svg2png_py

from main import evaluate_trained_model


class SvgChart(ttk.Frame):
    def __init__(self, master, font_database):
        super().__init__(master)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(self, background="white", highlightthickness=0)
        vertical = ttk.Scrollbar(
            self,
            orient="vertical",
            command=self.canvas.yview,
        )
        horizontal = ttk.Scrollbar(
            self,
            orient="horizontal",
            command=self.canvas.xview,
        )
        self.canvas.configure(
            yscrollcommand=vertical.set,
            xscrollcommand=horizontal.set,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        self.font_database = font_database
        self._image = None

    def clear(self):
        self.canvas.delete("all")
        self.canvas.configure(scrollregion=(0, 0, 0, 0))
        self._image = None

    def show_svg(self, svg_path):
        svg = Path(svg_path).read_text(encoding="utf-8")
        png_data = svg2png_py.svg_to_png(svg, self.font_database)
        with Image.open(BytesIO(png_data)) as image:
            self._image = ImageTk.PhotoImage(image.copy())
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self._image, anchor="nw")
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))


class EvaluationTab(ttk.Frame):
    SPLIT_LABELS = {
        "train": "Entrenamiento",
        "validation": "Validación",
        "test": "Prueba",
    }

    def __init__(self, master=None, on_evaluation_complete=None):
        super().__init__(master)
        self.training_result = None
        self.on_evaluation_complete = on_evaluation_complete
        font_database = svg2png_py.FontDatabase.system()

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=20, pady=10)
        ctk.CTkLabel(
            header,
            text="Evaluación",
            font=("TkDefaultFont", 25, "bold"),
        ).pack(side="left")
        self.evaluate_button = ctk.CTkButton(
            header,
            text="Evaluar modelo",
            command=self.evaluate,
            state="disabled",
        )
        self.evaluate_button.pack(side="right")

        self.results = ttk.Notebook(self)
        self.results.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        self.table_tab = ttk.Frame(self.results)
        self.results.add(self.table_tab, text="Resumen")
        self.weights_label = ctk.CTkLabel(
            self.table_tab,
            text="",
            wraplength=900,
            justify="left",
        )
        self.weights_label.pack(fill="x", padx=12, pady=10)

        table_frame = ttk.Frame(self.table_tab)
        table_frame.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        columns = ("split", "corpus", "model", "tokens", "perplexity")
        self.table = ttk.Treeview(table_frame, columns=columns, show="headings")
        for column, title, width in (
            ("split", "Conjunto", 130),
            ("corpus", "Corpus", 190),
            ("model", "Modelo", 150),
            ("tokens", "Tokens", 100),
            ("perplexity", "Perplejidad", 130),
        ):
            self.table.heading(column, text=title)
            self.table.column(column, width=width)
        scrollbar = ttk.Scrollbar(
            table_frame,
            orient="vertical",
            command=self.table.yview,
        )
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.reports_label = ctk.CTkLabel(
            self.table_tab,
            text="",
            wraplength=900,
            justify="left",
        )
        self.reports_label.pack(fill="x", padx=12, pady=(0, 10))

        self.charts = {}
        for split, label in self.SPLIT_LABELS.items():
            chart_tab = ttk.Frame(self.results)
            self.results.add(chart_tab, text=label)
            chart = SvgChart(chart_tab, font_database)
            chart.pack(fill="both", expand=True, padx=8, pady=8)
            self.charts[split] = chart

    def set_training_model(self, result):
        self.training_result = result
        self.evaluate_button.configure(state="normal")
        self._clear_results()

    def evaluate(self):
        if self.training_result is None:
            return
        try:
            result = evaluate_trained_model(self.training_result)
        except (FileNotFoundError, OSError, ValueError, RuntimeError) as error:
            messagebox.showerror(
                "Error de evaluación",
                str(error),
                parent=self,
            )
            return
        self._show_result(result)
        if self.on_evaluation_complete is not None:
            self.on_evaluation_complete(result)

    def _clear_results(self):
        for item in self.table.get_children():
            self.table.delete(item)
        self.weights_label.configure(text="")
        self.reports_label.configure(text="")
        for chart in self.charts.values():
            chart.clear()
        self.results.select(self.table_tab)

    def _show_result(self, result):
        weights = ", ".join(
            f"{self._model_label(order)}: {weight:.4f}"
            for order, weight in sorted(result["weights"].items())
        )
        source = (
            "ajustados con validación"
            if result.get("weights_source") == "validation"
            else "uniformes; validación no disponible"
        )
        self.weights_label.configure(
            text=f"Pesos finales ({source}): {weights}"
        )

        for item in self.table.get_children():
            self.table.delete(item)
        for split, rows in result["metrics"].items():
            if not rows:
                self.table.insert(
                    "",
                    "end",
                    values=(
                        self.SPLIT_LABELS[split],
                        "-",
                        "No disponible",
                        "-",
                        "N/D",
                    ),
                )
            for row in rows:
                self.table.insert(
                    "",
                    "end",
                    values=(
                        self.SPLIT_LABELS[split],
                        row["corpus"],
                        row["model"],
                        row["tokens"],
                        f'{row["perplexity"]:.4f}',
                    ),
                )
        for split, chart in self.charts.items():
            chart.show_svg(result["reports"][split][2])
        self.reports_label.configure(
            text=f"Reportes guardados en: {result['evaluation_dir']}"
        )

    @staticmethod
    def _model_label(order):
        return f"Skip-{abs(order)}" if order < 0 else f"{order}-grama"
