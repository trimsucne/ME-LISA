import math
from tkinter import ttk, filedialog as tkf, messagebox
from pathlib import Path
import customtkinter as ctk
from main import generate_next_word, generate_text, get_next_word_probabilities

class Card(ctk.CTkFrame):
    names = ["Unigrama", "Bigrama", "Trigrama"]
    def __init__(self, master, n_gram: int, **kwargs):
        super().__init__(master, **kwargs)
        self.n = n_gram
        self.num = ctk.StringVar(value="0")
        text = self.names[n_gram-1] if n_gram < 4 else f"{n_gram}-grama"
        ctk.CTkLabel(self, text=text, font=("TkDefaultFont", 15, "bold")).pack(side="left", pady = 5, padx=5)
        ctk.CTkEntry(self, width=48, corner_radius=10, textvariable=self.num).pack(pady = 5, padx=5)

class GenerateTab(ttk.Frame):
    def __init__(self, master=None):
        super().__init__(master)
        self.probs_output_dir = None
        
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(side="top", fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(top, text="Generación", font=('TkDefaultFont', 25, "bold")).pack(side="left")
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
        
        ctk.CTkButton(
            miniFrame,
            corner_radius=5,
            text="Generar palabra",
            font=("TkDefaultFont", 15, "bold"),
            command=self.generate_one_word,
        ).pack(side="right", padx = 5)
        ctk.CTkButton(
            miniFrame,
            corner_radius=5,
            text="Generar",
            font=("TkDefaultFont", 15, "bold"),
            command=self.generate_full_text,
        ).pack(side="right", padx=5)
        self.num_words = ctk.CTkEntry(miniFrame, corner_radius=5, placeholder_text="# palabras")
        self.num_words.pack(side="right", padx=5)
        
        self.output_text = ctk.CTkTextbox(txtOutFrame, height=100, corner_radius=10)
        self.output_text.pack(fill="both", expand=True, pady=5, padx=10)

    def set_model_dir(self, probs_output_dir, model_orders):
        model_orders = tuple(sorted(model_orders))
        if not model_orders:
            raise ValueError("At least one n-gram order must be selected")

        for card in self.weight_cards:
            card.destroy()
        self.weight_cards.clear()
        if self.model_placeholder.winfo_exists():
            self.model_placeholder.destroy()
        self.probs_output_dir = Path(probs_output_dir)
        self.model_orders = model_orders

        default_weight = 1.0 / len(self.model_orders)
        for order in self.model_orders:
            card = Card(self.cards_frame, order)
            card.num.set(str(default_weight))
            card.pack(side="left", padx=10, pady=5)
            self.weight_cards.append(card)

    def _weights(self):
        if not self.weight_cards:
            raise ValueError("Entrena un modelo antes de configurar pesos")
        weights = {}
        for card in self.weight_cards:
            value = card.num.get().strip()
            try:
                weight = float(value)
            except ValueError as error:
                raise ValueError(f"Peso de {card.n}-grama debe ser numérico") from error
            if weight < 0:
                raise ValueError("Los pesos no pueden ser negativos")
            if weight:
                weights[card.n] = weight
        if not weights:
            raise ValueError("Ingresa al menos un peso mayor que cero")
        if not math.isclose(sum(weights.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Los pesos de n-gramas deben sumar 1")
        return weights

    def _require_model(self):
        if self.probs_output_dir is None:
            raise ValueError("Entrena un modelo antes de generar texto")

    def _base(self):
        return self.base_text.get("1.0", "end").strip()

    def _probabilities(self, weights, base):
        return get_next_word_probabilities(weights, self.probs_output_dir, base)

    def _generate_text(self, weights, base, word_count):
        return generate_text(
            weights,
            self.probs_output_dir,
            base,
            word_count,
        )

    def _show_probabilities(self, probabilities):
        for row in self.words.get_children():
            self.words.delete(row)
        for word, probability in sorted(
            probabilities.items(),
            key=lambda item: (-item[1], item[0]),
        ):
            self.words.insert("", "end", values=(word, f"{probability:.2%}"))

    def generate_full_text(self):
        try:
            self._require_model()
            weights = self._weights()
            try:
                word_count = int(self.num_words.get().strip())
            except ValueError as error:
                raise ValueError("Ingresa un número de palabras válido") from error
            if word_count < 1:
                raise ValueError("El número de palabras debe ser mayor que cero")
            base = self._base()
            probabilities = self._probabilities(weights, base)
            text = self._generate_text(weights, base, word_count)
            self._show_probabilities(probabilities)
            self.output_text.delete("1.0", "end")
            self.output_text.insert("1.0", text)
        except (FileNotFoundError, OSError, ValueError) as error:
            messagebox.showerror("Error de generación", str(error), parent=self)

    def generate_one_word(self):
        try:
            self._require_model()
            weights = self._weights()
            current_text = self.output_text.get("1.0", "end").strip()
            base = current_text or self._base()
            word, probabilities = generate_next_word(
                weights,
                self.probs_output_dir,
                base,
            )
            self._show_probabilities(probabilities)
            self.random.delete(0, "end")
            self.random.insert(0, word)
            self.output_text.delete("1.0", "end")
            self.output_text.insert("1.0", f"{base} {word}".strip())
        except (FileNotFoundError, OSError, ValueError) as error:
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
