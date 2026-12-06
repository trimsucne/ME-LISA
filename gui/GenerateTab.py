import tkinter as tk
from tkinter import ttk, filedialog as tkf
from tkinterdnd2 import TkinterDnD as td, DND_FILES
from pathlib import Path
from collections.abc import Callable
import customtkinter as ctk

class Card(ctk.CTkFrame):
    names = ["Unigrama", "Bigrama", "Trigrama"]
    def __init__(self, master, n_gram: int, **kwargs):
        super().__init__(master, **kwargs)
        self.n = n_gram
        self.num = ctk.StringVar(value="0")
        text = self.names[n_gram-1] if n_gram < 4 else f"{n_gram}-grama"
        ctk.CTkLabel(self, text=text, font=("TkDefaultFont", 15, "bold")).pack(side="left", pady = 5, padx=5)
        ctk.CTkEntry(self, width=48, corner_radius=10, validate="all", validatecommand="%d", textvariable=self.num).pack(pady = 5, padx=5)

class GenerateTab(ttk.Frame):
    def __init__(self, master = None):
        super().__init__(master)
        
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(side="top", fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(top, text="Generación", font=('TkDefaultFont', 25, "bold")).pack(side="left")
        ctk.CTkButton(top, text="Guardar", font=('TkDefaultFont', 20, "bold")).pack(side="right")
        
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
        txtInp = ctk.CTkTextbox(txtInpFrame, height=50, corner_radius=10)
        txtInp.pack(fill="both", pady=5, padx=10)
        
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
        
        cardsFrame = ctk.CTkScrollableFrame(
            weightsFrame,
            height=nextWord.winfo_reqheight()-48,
            fg_color="transparent",
            orientation="horizontal"
        )
        cardsFrame.pack(fill="x", expand=True)
        
        for n in range(1, 10):
            nwCard = Card(cardsFrame, n)
            nwCard.pack(side="left", padx=10, pady=5)
        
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
            font=("TkDefaultFont", 15, "bold")
        ).pack(side="right", padx = 5)
        ctk.CTkButton(
            miniFrame,
            corner_radius=5,
            text="Generar",
            font=("TkDefaultFont", 15, "bold")
        ).pack(side="right", padx=5)
        numWords = ctk.CTkEntry(miniFrame, corner_radius=5, placeholder_text="# palabras")
        numWords.pack(side="right", padx=5)
        
        txtInp = ctk.CTkTextbox(txtOutFrame, height=100, corner_radius=10)
        txtInp.pack(fill="both", expand=True, pady=5, padx=10)
        
        