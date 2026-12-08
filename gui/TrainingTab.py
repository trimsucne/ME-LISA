import tkinter as tk
from tkinter import ttk, filedialog as tkf, font
from tkinter import messagebox
from tkinterdnd2 import TkinterDnD as td, DND_FILES
from pathlib import Path
from collections.abc import Callable
import customtkinter as ctk
from .TrainingInterface import DEFAULT_INP_DIR, DEFAULT_OUT_DIR, processFiles

class FileDragDrop(ctk.CTkFrame):
    def __init__(self, master = None, cnf = {}, onChange: Callable[[FileDragDrop]]|None = None, **kw):
        self._fg = ctk.ThemeManager.theme["CTkButton"]["fg_color"][0]
        self._hover_soft = ctk.ThemeManager.theme["CTkButton"]["hover_color"][0]
        self._hover_hard = ctk.ThemeManager.theme["CTkButton"]["hover_color"][1]
        super().__init__(master, fg_color=self._fg, corner_radius=20, **kw)
        
        self._path = Path()
        self._text = tk.StringVar()
        kw.pop("textvarianle", None)
        self._lbl0 = ctk.CTkLabel(self, font=("TkDefaultFont", 15, "bold"), text="Arrastra los\narchivos aquí")
        self._lbl0.pack(padx=20, pady=5)
        self.lblFont = ctk.CTkFont(size=8)
        self._lbl = ctk.CTkLabel(self, height=10, font=self.lblFont, textvariable=self._text)
        self._lbl.pack(expand=True, fill="x", padx=6, pady=6)
        
        self.bind("<Enter>", lambda e: self.setColor(self._hover_soft))
        self.bind("<Leave>", lambda e: self.setColor(self._fg))
        self.bind("<B1-Motion>", lambda e: self.setColor(self._hover_hard))
        self.bind("<ButtonRelease-1>", self.clickHandle)
        self._lbl0.bind("<Enter>", lambda e: self.setColor(self._hover_soft))
        self._lbl0.bind("<Leave>", lambda e: self.setColor(self._fg))
        self._lbl0.bind("<B1-Motion>", lambda e: self.setColor(self._hover_hard))
        self._lbl0.bind("<ButtonRelease-1>", self.clickHandle)
        self._lbl.bind("<Enter>", lambda e: self.setColor(self._hover_soft))
        self._lbl.bind("<Leave>", lambda e: self.setColor(self._fg))
        self._lbl.bind("<B1-Motion>", lambda e: self.setColor(self._hover_hard))
        self._lbl.bind("<ButtonRelease-1>", self.clickHandle)
        
        self.drop_target_register(DND_FILES)
        self.dnd_bind("<<Drop>>", self.dropHandle)
        self.dnd_bind("<<DropEnter>>", lambda e: self.setColor(self._hover_hard))
        self.dnd_bind("<<DropLeave>>", lambda e: self.setColor(self._fg))
        
        self.onChange = onChange
    
    def setOnChange(self, onChange: Callable[[FileDragDrop]]):
        self.onChange = onChange
    
    def setColor(self, color):
        self.configure(fg_color=color)
    
    def shortenText(self) -> str:
        width = self._lbl.winfo_width() - 5
        if self.lblFont.measure(ret:=str(self._path)) <= width:
            return ret
        past = []
        for part in reversed(self._path.parts[1:]):
            new = "../"+"/".join([part] + past)
            if self.lblFont.measure(new) <= width:
                past.insert(0, part)
            else:
                break
        
        if past:
            return "../" + "/".join(past)
        elif self.lblFont.measure(ret:="../"+self._path.stem) <= width:
            return ret
        else:
            while self.lblFont.measure(ret + "...") > width and len(ret) > 3:
                ret = ret[:-1]
            return ret + "..."
    
    def clickHandle(self, event):
        files = tkf.askopenfilenames(initialdir=str(DEFAULT_INP_DIR), filetypes=(("Archivos de texto","*.txt"), ("Todos los archivos", "*")))

        for file in files:
            self.path = file
    
    def dropHandle(self, event):
        files = self.winfo_toplevel().splitlist(event.data)
        for file in files:
            self.text = file
    
    def setPathText(self, string):
        path = Path(string)
        if path.is_file():
            self._path = path
            self._text.set(self.shortenText())
            if self.onChange is not None: self.onChange(self)
        else:
            print(f"Saltando \"{path.name}\", porque no es un archivo")
    
    @property
    def path(self): return self._path
    path = path.setter(setPathText)
        
    @property
    def text(self): return self._text.get()
    text = text.setter(setPathText)

class FileFrame(ctk.CTkFrame):
    def __init__(self, master, path: Path, name: str, text: str, scrollBind: Callable[[tk.Event]], pathSet: set[Path]):
        super().__init__(master, corner_radius=10)
        self._path = path
        self._name = name
        
        (lbl:=ctk.CTkLabel(self, text=name, font=("TkDefaultFont", 12, "bold"))).grid(row=0, column=0, padx=5)
        (btn:=ctk.CTkButton(
            self,
            width=28,
            text="X",
            font=("TkDefaultFont", 15, "bold"),
            command=self.destroy
        )).grid(row=0, column=1, padx=5)
        
        self.text = ctk.CTkTextbox(self, activate_scrollbars=False)
        self.text.grid(row=1,column=0, columnspan=2, padx=20)
        
        self.text.insert("0.0", text)
        self.text.configure(state="disabled")
        
        self.bind("<MouseWheel>", scrollBind)
        btn.bind("<MouseWheel>", scrollBind)
        lbl.bind("<MouseWheel>", scrollBind)
        self.text.bind("<Shift-MouseWheel>", scrollBind)
        self.text.bind("<Shift-Button-4>", scrollBind)
        self.text.bind("<Shift-Button-5>", scrollBind)
        
        self._pathSet = pathSet
    
    def destroy(self):
        if self._path in self._pathSet:
            self._pathSet.remove(self._path)
        return super().destroy()
        

class TrainingTab(ttk.Frame):
    def __init__(self, master, on_model_trained, submit_task):
        super().__init__(master)
        self.on_model_trained = on_model_trained
        self.submit_task = submit_task
        
        top = tk.Frame(self)
        top.pack(side="top", fill="x", padx=20)
        
        lbl = ctk.CTkLabel(top, text="Entrenamiento", font=('TkDefaultFont', 25, "bold"))
        lbl.pack(anchor="w", side="left", pady=10)
        
        self.status_label = ctk.CTkLabel(top, text="")
        self.status_label.pack(side="right", padx=12)
        self.train_button = ctk.CTkButton(
            top,
            text="Entrenar",
            command=self.train,
        )
        self.train_button.pack(side="right")
        ctk.CTkButton(
            top,
            text="Cargar",
            command=self.load
        ).pack(side="right", padx=10)
        
        fileUp = ctk.CTkFrame(self)
        fileUp.pack(expand=True, fill="both")
        self.DnD = FileDragDrop(fileUp, onChange=self.newFile)
        self.DnD.pack(padx=20, side="left")
        
        self.filePaths = set()
        
        self.files = ctk.CTkScrollableFrame(fileUp, orientation="horizontal")
        self.files.pack(expand=True, fill="both", side="right")
        self.files.bind("<MouseWheel>", self.scrollUpdate)
        
        models = ctk.CTkFrame(self)
        models.pack(fill="both", pady=20)
        
        ctk.CTkLabel(
            models,
            text="Ingresa los modelos a utilizar:",
            font=("TkDefaultFont", 15, "bold")
        ).pack(side="left", padx=20)
        selection = ctk.CTkFrame(models, fg_color="transparent", corner_radius=10)
        selection.pack(side="right", fill="both", expand=True, pady=20)
        ctk.CTkLabel(selection, text="N-gramas").grid(row=0, column=0, padx=5)
        orderInput = ctk.CTkFrame(selection, fg_color="transparent")
        orderInput.grid(row=0, column=1, sticky="w", padx=10, pady=(5, 0))
        self.order_entry = ctk.CTkEntry(
            orderInput,
            width=75,
            corner_radius=10,
            placeholder_text="Orden",
        )
        self.order_entry.pack(side="left", padx=(0, 5))
        ctk.CTkButton(
            orderInput,
            text="Añadir",
            width=70,
            command=self.add_ngram_order,
        ).pack(side="left")

        self.ngram_choices = {}
        self.ngram_choices_frame = ctk.CTkScrollableFrame(
            selection,
            orientation="horizontal",
            height=40,
            fg_color="transparent",
        )
        self.ngram_choices_frame.grid(
            row=1, column=1, sticky="ew", padx=10, pady=(0, 5)
        )
        ctk.CTkLabel(selection, text="skip-grama").grid(row=2, column=0, padx=5)
        skipInput = ctk.CTkFrame(selection, fg_color="transparent")
        skipInput.grid(row=2, column=1, sticky="w", padx=10, pady=(5, 0))
        self.skip_entry = ctk.CTkEntry(
            skipInput,
            width=75,
            corner_radius=10,
            placeholder_text="Saltos",
        )
        self.skip_entry.pack(side="left", padx=(0, 5))
        ctk.CTkButton(
            skipInput,
            text="Añadir",
            width=70,
            command=self.add_skip_order,
        ).pack(side="left")
        self.skip_choices = {}
        self.skip_choices_frame = ctk.CTkScrollableFrame(
            selection,
            orientation="horizontal",
            height=40,
            fg_color="transparent",
        )
        self.skip_choices_frame.grid(
            row=3, column=1, sticky="ew", padx=10, pady=(0, 5)
        )

        selection.columnconfigure(0, weight=1)
        selection.columnconfigure(1, weight=2)
    
    def load(self):
        trainedDir = Path(tkf.askdirectory(
            initialdir=DEFAULT_OUT_DIR,
            mustexist=True,
            title="Seleccione carpeta de probabilidades"
        ))
        
        if not trainedDir.exists():
            messagebox.showerror("Directorio invalido", "El directorio seleccionado no existe.")
            return
        
        tokenPath = trainedDir / "tokenization"
        probPath = trainedDir / "probabilities" / "probs"
        if not tokenPath.exists() or not probPath.exists():
            messagebox.showerror("Directorio invalido", "El directorio seleccionado no contiene la estructura correcta.")
        
        corpus = tuple(
            d.name
            for d in tokenPath.iterdir()
            if d.is_dir()
        )
        
        grams = tuple(
            int(f.name[:-10])
            for f in probPath.iterdir()
            if f.is_file() and f.name[-10:] == "-gram.json"
        )
        # print(probPath, *(f.name for f in trainedDir.iterdir()))
        
        err = ""
        if not grams:
            err = "No se encontró la información de probabilidades."
            if not corpus:
                err = err[:-1] + " ni de tokenización."
        elif not corpus:
            err = "No se encontró la información de tokenización."
        
        if err:
            messagebox.showerror("Directorio invalido", err)
            return
        
        eqProbs = 1.0 / len(grams)
        
        self.on_model_trained({
            "output_dir": trainedDir,
            "probabilities_dir": probPath,
            "token_output_dir": tokenPath,
            "weights": {g:eqProbs for g in grams},
            "model_orders": grams,
            "corpus_names": corpus
        })
    
    def _add_model_choice(self, order, choices, frame, label):
        if order in choices:
            choices[order].set(True)
            return
        selected = tk.BooleanVar(value=True)
        checkbox = ctk.CTkCheckBox(
            frame,
            text=label,
            variable=selected,
        )
        checkbox.pack(side="left", padx=8, pady=5)
        choices[order] = selected

    def add_ngram_order(self):
        value = self.order_entry.get().strip()
        try:
            order = int(value)
        except ValueError:
            messagebox.showerror(
                "Orden inválido",
                "Ingresa un número entero positivo.",
                parent=self,
            )
            return
        if order < 1:
            messagebox.showerror(
                "Orden inválido",
                "El orden n-grama debe ser mayor que cero.",
                parent=self,
            )
            return
        labels = {1: "Unigrama", 2: "Bigrama", 3: "Trigrama"}
        self._add_model_choice(
            order,
            self.ngram_choices,
            self.ngram_choices_frame,
            labels.get(order, f"{order}-grama"),
        )
        self.order_entry.delete(0, "end")

    def add_skip_order(self):
        value = self.skip_entry.get().strip()
        try:
            skip_distance = int(value)
        except ValueError:
            messagebox.showerror(
                "Orden inválido",
                "Ingresa un número entero positivo de saltos.",
                parent=self,
            )
            return
        if skip_distance < 1:
            messagebox.showerror(
                "Orden inválido",
                "La cantidad de saltos debe ser mayor que cero.",
                parent=self,
            )
            return
        self._add_model_choice(
            -skip_distance,
            self.skip_choices,
            self.skip_choices_frame,
            f"Skip-{skip_distance}",
        )
        self.skip_entry.delete(0, "end")

    def selected_model_orders(self):
        ngram_orders = (
            order
            for order, selected in sorted(self.ngram_choices.items())
            if selected.get()
        )
        skip_orders = (
            order
            for order, selected in sorted(self.skip_choices.items())
            if selected.get()
        )
        return tuple(sorted((*ngram_orders, *skip_orders)))
    
    def scrollUpdate(self, event):
        if self.files._parent_canvas.xview() == (0.0, 1.0):
            print("blocked")
            return
        if event.num == 4:
            self.files._parent_canvas.xview_scroll(-1, "units")
        elif event.num == 5:
            self.files._parent_canvas.xview_scroll(1, "units")
        else:
            delta = int(-1 * (event.delta / 120)) if abs(event.delta) >= 120 else int(-1 * event.delta)
            self.files._parent_canvas.xview_scroll(delta, "units")
    
    def train(self):
        model_orders = self.selected_model_orders()
        if not model_orders:
            messagebox.showerror(
                "Modelos requeridos",
                "Añade y selecciona al menos un modelo n-grama o skip-grama.",
                parent=self,
            )
            return
        if not self.filePaths:
            messagebox.showerror(
                "Corpus requeridos",
                "Añade al menos un archivo .txt para entrenar.",
                parent=self,
            )
            return

        saveTo = tkf.askdirectory(title="Guardar Entrenamiento", parent=self,initialdir=DEFAULT_OUT_DIR, mustexist=False)
        if saveTo:
            files = set(self.filePaths)
            self.submit_task(
                "Entrenamiento",
                lambda: processFiles(files, Path(saveTo), model_orders),
                self._training_completed,
                self._training_failed,
            )

    def set_busy(self, busy, task_name):
        self.train_button.configure(state="disabled" if busy else "normal")
        self.status_label.configure(
            text="Entrenando..." if busy and task_name == "Entrenamiento" else ""
        )

    def _training_completed(self, result):
        if self.on_model_trained is not None:
            self.on_model_trained(result)
        messagebox.showinfo(
            "Entrenamiento completado",
            f"Modelo entrenado.\nModelos disponibles en:\n"
            f"{result['probabilities_dir']}\n\n"
            "Para ver métricas, abre Evaluación y pulsa «Evaluar modelo».",
            parent=self,
        )

    def _training_failed(self, error):
        messagebox.showerror("Error de entrenamiento", str(error), parent=self)
    
    def newFile(self, newFile: FileDragDrop):
        if newFile.path not in self.filePaths:
            self.filePaths.add(newFile.path)
            try:
                with open(newFile.path, "r", encoding="utf-8") as f:
                    prev = f.read(512)
            except:
                print(f"Couldn't read file \"{newFile.text}\"")
                return
            
            FileFrame(self.files, newFile.path, newFile.text, prev, self.scrollUpdate, self.filePaths).pack(side="left", fill="y", expand=True, padx=10)