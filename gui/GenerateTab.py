import math
from tkinter import ttk, filedialog as tkf, messagebox
from pathlib import Path
import customtkinter as ctk
from main import generate_next_word, generate_text_with_details

class Card(ctk.CTkFrame):
    names = ["Unigrama", "Bigrama", "Trigrama"]
    def __init__(self, master, n_gram: int, **kwargs):
        super().__init__(master, **kwargs)
        self.n = n_gram
        self.num = ctk.StringVar(value="0")
        if n_gram < 0:
            text = f"Skip-{abs(n_gram)}"
        else:
            text = self.names[n_gram - 1] if n_gram < 4 else f"{n_gram}-grama"
        ctk.CTkLabel(self, text=text, font=("TkDefaultFont", 15, "bold")).pack(side="left", pady = 5, padx=5)
        ctk.CTkEntry(self, width=48, corner_radius=10, textvariable=self.num).pack(pady = 5, padx=5)

class GenerateTab(ttk.Frame):
    def __init__(self, master, submit_task):
        super().__init__(master)
        self.submit_task = submit_task
        self.probs_output_dir = None
        
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(side="top", fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(top, text="Generación", font=('TkDefaultFont', 25, "bold")).pack(side="left")
        self.status_label = ctk.CTkLabel(top, text="")
        self.status_label.pack(side="left", padx=12)
        ctk.CTkButton(
            top,
            text="Guardar",
            font=('TkDefaultFont', 20, "bold"),
            command=self.save_text,
        ).pack(side="right")
        
        # base text input
        txtInpFrame = ctk.CTkFrame(self, corner_radius=20)
        txtInpFrame.pack(side="top", fill="x", pady=10)
        
        miniFrame = ctk.CTkFrame(txtInpFrame, fg_color="transparent")
        miniFrame.pack(side="top", fill="x")
        ctk.CTkLabel(
            miniFrame,
            text="Texto base (opcional)",
            font=("TkDefaultFont", 15, "bold")
        ).pack(side="left", fill="both", pady=5, padx=10)
        self.base_text = ctk.CTkTextbox(txtInpFrame, height=50, corner_radius=10)
        self.base_text.pack(fill="both", pady=5, padx=10)
        
        middleFrame = ctk.CTkFrame(self, fg_color="transparent")
        middleFrame.pack(fill="x", pady=10)
        
        # next word
        nextWord = ctk.CTkFrame(middleFrame, corner_radius=20)
        nextWord.pack(side="right", padx=5)
        
        ctk.CTkLabel(nextWord, text="Siguiente palabra", font=("TkDefaultFont", 15, "bold")).grid(
            row=0, column=0)
        
        scrollWrap = ctk.CTkFrame(nextWord, fg_color="transparent")
        scrollWrap.grid(row=1, column=0, rowspan=2)
        COLS = [("word", "Palabras", 100), ("percent", "Probabilidad", 100)]
        self.words = ttk.Treeview(scrollWrap, columns=[c[0] for c in COLS], show="headings", style="CTk.Treeview", height=3)
        self.words.tag_configure(
            "generated",
            background="#dbeafe",
            foreground="#1d4ed8",
        )
        for col, head, width in COLS:
            self.words.heading(col, text=head)
            self.words.column(col, width=width)
        self.words.pack(side="left")
        self.words.update()
        ctk.CTkScrollbar(scrollWrap, height=self.words.cget("height"), command=self.words.yview).pack(side="right", fill="y")
        
        ctk.CTkLabel(nextWord, text="Número Generado", font=("TkDefaultFont", 15, "bold")).grid(
            row=1, column=1)
        
        self.random = ctk.CTkEntry(nextWord,width=100, corner_radius=10)
        self.random.grid(row=2,column=1)
        
        nextWord.columnconfigure(0, weight=1)
        nextWord.update()
        
        # weights input
        nextWord.update_idletasks()
        weightsFrame =  ctk.CTkFrame(middleFrame, corner_radius=20)
        weightsFrame.pack(side="right", fill="x", expand=True, padx=5)
        
        ctk.CTkLabel(weightsFrame, text="Pesos de los n-gramas", font=("TkDefaultFont", 15, "bold")).pack(
            side="top")
        
        self.cards_frame = ctk.CTkScrollableFrame(
            weightsFrame,
            height=nextWord.winfo_reqheight()-48,
            fg_color="transparent",
            orientation="horizontal"
        )
        self.cards_frame.pack(fill="x", expand=True)
        self.weight_cards = []
        self.model_orders = ()
        self.model_placeholder = ctk.CTkLabel(
            self.cards_frame,
            text="Entrena un modelo para configurar sus pesos",
        )
        self.model_placeholder.pack(side="left", padx=10, pady=5)
        
        # output
        txtOutFrame = ctk.CTkFrame(self, corner_radius=20)
        txtOutFrame.pack(side="top", fill="both", expand=True, pady=10)
        
        miniFrame = ctk.CTkFrame(txtOutFrame, fg_color="transparent")
        miniFrame.pack(side="top", fill="x", pady=5)
        ctk.CTkLabel(
            miniFrame,
            text="Texto generado",
            font=("TkDefaultFont", 15, "bold")
        ).pack(side="left", fill="both", pady=5, padx=10)
        
        self.generate_one_button = ctk.CTkButton(
            miniFrame,
            corner_radius=5,
            text="Generar palabra",
            font=("TkDefaultFont", 15, "bold"),
            command=self.generate_one_word,
        )
        self.generate_one_button.pack(side="right", padx=5)
        self.generate_text_button = ctk.CTkButton(
            miniFrame,
            corner_radius=5,
            text="Generar",
            font=("TkDefaultFont", 15, "bold"),
            command=self.generate_full_text,
        )
        self.generate_text_button.pack(side="right", padx=5)
        self.num_words = ctk.CTkEntry(miniFrame, corner_radius=5, placeholder_text="# palabras")
        self.num_words.pack(side="right", padx=5)
        ctk.CTkLabel(miniFrame, text="Top-k").pack(side="right", padx=(8, 2))
        self.top_k_entry = ctk.CTkEntry(
            miniFrame,
            width=55,
            corner_radius=5,
            placeholder_text="10",
        )
        self.top_k_entry.insert(0, "10")
        self.top_k_entry.pack(side="right", padx=5)
        
        self.output_text = ctk.CTkTextbox(txtOutFrame, height=100, corner_radius=10)
        self.output_text.pack(fill="both", expand=True, pady=5, padx=10)

    def set_model_dir(self, training_result):
        probs_output_dir = Path(training_result["probabilities_dir"])
        weights = training_result["weights"]
        model_orders = tuple(sorted(training_result["model_orders"]))
        if not model_orders:
            raise ValueError("At least one model order must be selected")

        for card in self.weight_cards:
            card.destroy()
        self.weight_cards.clear()
        if self.model_placeholder is not None and self.model_placeholder.winfo_exists():
            self.model_placeholder.destroy()
            self.model_placeholder = None
        self.probs_output_dir = probs_output_dir
        self.model_orders = model_orders

        for order in self.model_orders:
            card = Card(self.cards_frame, order)
            card.num.set(str(weights[order]))
            card.pack(side="left", padx=10, pady=5)
            self.weight_cards.append(card)
        self.output_text.delete("1.0", "end")
        self.random.delete(0, "end")
        for row in self.words.get_children():
            self.words.delete(row)

    def set_model_weights(self, evaluation_result):
        weights = evaluation_result["weights"]
        for card in self.weight_cards:
            card.num.set(str(weights[card.n]))

    def _weights(self):
        if not self.weight_cards:
            raise ValueError("Entrena un modelo antes de configurar pesos")
        weights = {}
        for card in self.weight_cards:
            value = card.num.get().strip()
            try:
                weight = float(value)
            except ValueError as error:
                raise ValueError(
                    f"Peso de {self._model_label(card.n)} debe ser numérico"
                ) from error
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("Los pesos deben ser números finitos no negativos")
            if weight:
                weights[card.n] = weight
        if not weights:
            raise ValueError("Ingresa al menos un peso mayor que cero")
        if not math.isclose(sum(weights.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Los pesos de n-gramas deben sumar 1")
        return weights

    @staticmethod
    def _model_label(order):
        return f"Skip-{abs(order)}" if order < 0 else f"{order}-grama"

    def _require_model(self):
        if self.probs_output_dir is None:
            raise ValueError("Entrena un modelo antes de generar texto")
        return self.probs_output_dir

    def _base(self):
        return self.base_text.get("1.0", "end").strip()

    def _top_k(self):
        try:
            top_k = int(self.top_k_entry.get().strip())
        except ValueError as error:
            raise ValueError("Ingresa un valor entero positivo para Top-k") from error
        if top_k < 1:
            raise ValueError("Top-k debe ser mayor que cero")
        return top_k

    def _show_probabilities(self, probabilities, generated_word=None):
        for row in self.words.get_children():
            self.words.delete(row)
        for word, probability in probabilities.items():
            tags = ("generated",) if word == generated_word else ()
            self.words.insert(
                "",
                "end",
                values=(word, f"{probability:.2%}"),
                tags=tags,
            )

    def generate_full_text(self):
        try:
            probabilities_dir = self._require_model()
            weights = self._weights()
            top_k = self._top_k()
            try:
                word_count = int(self.num_words.get().strip())
            except ValueError as error:
                raise ValueError("Ingresa un número de palabras válido") from error
            if word_count < 1:
                raise ValueError("El número de palabras debe ser mayor que cero")
            base = self._base()
        except (FileNotFoundError, OSError, ValueError) as error:
            messagebox.showerror("Error de generación", str(error), parent=self)
            return
        self.submit_task(
            "Generación",
            lambda: generate_text_with_details(
                weights,
                probabilities_dir,
                base,
                word_count,
                top_k,
            ),
            self._full_text_generated,
            self._generation_failed,
        )

    def generate_one_word(self):
        try:
            probabilities_dir = self._require_model()
            weights = self._weights()
            top_k = self._top_k()
            current_text = self.output_text.get("1.0", "end").strip()
            base = current_text or self._base()
        except (FileNotFoundError, OSError, ValueError) as error:
            messagebox.showerror("Error de generación", str(error), parent=self)
            return
        self.submit_task(
            "Generación",
            lambda: generate_next_word(
                weights,
                probabilities_dir,
                base,
                top_k,
            ),
            lambda result: self._one_word_generated(base, result),
            self._generation_failed,
        )

    def set_busy(self, busy, task_name):
        state = "disabled" if busy else "normal"
        self.generate_one_button.configure(state=state)
        self.generate_text_button.configure(state=state)
        self.status_label.configure(
            text="Generando..." if busy and task_name == "Generación" else ""
        )

    def _full_text_generated(self, result):
        text, sample, probabilities, generated_word = result
        self._show_probabilities(probabilities, generated_word)
        self.random.delete(0, "end")
        self.random.insert(0, f"{sample:.4f}")
        self.output_text.delete("1.0", "end")
        self.output_text.insert("1.0", text)

    def _one_word_generated(self, base, result):
        word, probabilities, sample = result
        self._show_probabilities(probabilities, word)
        self.random.delete(0, "end")
        self.random.insert(0, f"{sample:.4f}")
        self.output_text.delete("1.0", "end")
        self.output_text.insert("1.0", f"{base} {word}".strip())

    def _generation_failed(self, error):
        messagebox.showerror("Error de generación", str(error), parent=self)

    def save_text(self):
        text = self.output_text.get("1.0", "end").strip()
        if not text:
            messagebox.showerror("Error", "No hay texto generado para guardar", parent=self)
            return
        file_path = tkf.asksaveasfilename(
            parent=self,
            title="Guardar texto generado",
            defaultextension=".txt",
            filetypes=(("Archivos de texto", "*.txt"),),
        )
        if file_path:
            try:
                Path(file_path).write_text(text, encoding="utf-8")
            except OSError as error:
                messagebox.showerror("Error al guardar", str(error), parent=self)
