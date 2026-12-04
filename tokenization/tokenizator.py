#!/usr/bin/env python3
"""Tokenize text corpora and prepare train, validation, and test files."""

import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


INICIO = "<s>"
FIN = "</s>"

FIN_ORACION = {".", "?", "!", "…"}
CIERRE = {".", "?", "!", "…", '"', "”", "»", ")"}
RAYAS = "-–—‒―"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "default_input"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def tokenizar_plano(texto):
    """Convert text to flat tokens while preserving capitalization."""
    tokens = []
    actual = []
    n = len(texto)

    def cerrar():
        if actual:
            tokens.append("".join(actual))
            actual.clear()

    i = 0
    while i < n:
        c = texto[i]
        siguiente = texto[i + 1] if i + 1 < n else ""
        if c.isalnum():
            actual.append(c)
        elif c in "'’" and actual and actual[-1].isalnum() and siguiente.isalnum():
            actual.append("'")
        elif c in ".," and actual and actual[-1].isdigit() and siguiente.isdigit():
            actual.append(c)
        elif c == "." and texto[i:i + 3] == "...":
            cerrar()
            tokens.append("…")
            i += 2
        elif c.isspace():
            cerrar()
        elif c in RAYAS:
            cerrar()
            tokens.append("-")
        else:
            cerrar()
            tokens.append(c)
        i += 1
    cerrar()
    return tokens


def _empieza_en_minuscula(token):
    return token[:1].isalpha() and token[:1].islower()


def _continua_oracion(tokens, i):
    """Return whether token i continues the sentence ending before it."""
    token = tokens[i]
    if _empieza_en_minuscula(token) or token in {",", ";", ":"}:
        return True
    return (
        token == "-"
        and i + 1 < len(tokens)
        and _empieza_en_minuscula(tokens[i + 1])
    )


def dividir_oraciones(tokens):
    """Split flat tokens into lowercase sentences framed by <s> and </s>."""
    oraciones = []
    actual = []
    terminada = False
    for i, token in enumerate(tokens):
        if terminada and token not in CIERRE:
            if _continua_oracion(tokens, i):
                terminada = False
            else:
                oraciones.append(actual)
                actual = []
                terminada = False
        actual.append(token)
        if token in FIN_ORACION:
            terminada = True
    if actual:
        oraciones.append(actual)
    return [[INICIO] + [token.lower() for token in oracion] + [FIN]
            for oracion in oraciones]


def es_encabezado(parrafo):
    """Identify short titles or numbering without terminal punctuation."""
    parrafo = parrafo.strip()
    if not parrafo or "\n" in parrafo or len(parrafo.split()) > 8:
        return False
    if parrafo[0] in "-–—«»¿¡\"“”(":
        return False
    return parrafo[-1] not in ".?!…»\"”:;,)"


def tokenizar(texto, quitar_encabezados=True):
    """Convert text into sentences, one line per sentence."""
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    parrafos = []
    lineas = []
    for linea in texto.split("\n"):
        if linea.strip() == "":
            if lineas:
                parrafos.append("\n".join(lineas))
                lineas = []
        else:
            lineas.append(linea)
    if lineas:
        parrafos.append("\n".join(lineas))

    oraciones = []
    for parrafo in parrafos:
        if quitar_encabezados and es_encabezado(parrafo):
            continue
        oraciones.extend(dividir_oraciones(tokenizar_plano(parrafo)))
    return oraciones


def dividir_corpus(oraciones, p_train=0.8, p_val=0.1):
    """Split contiguous sentences into train, validation, and test subsets."""
    if p_train < 0 or p_val < 0 or p_train + p_val > 1:
        raise ValueError("p_train and p_val must be non-negative and sum to at most 1")
    n = len(oraciones)
    a = int(n * p_train)
    b = int(n * (p_train + p_val))
    return oraciones[:a], oraciones[a:b], oraciones[b:]


def estadisticas(train, val, test):
    def total(oraciones):
        return sum(len(oracion) for oracion in oraciones)

    resultado = {}
    for nombre, parte in (("train", train), ("val", val), ("test", test)):
        resultado[nombre] = {
            "oraciones": len(parte),
            "tokens": total(parte),
        }
    return resultado


def guardar_oraciones(ruta, oraciones):
    with open(ruta, "w", encoding="utf-8") as archivo:
        for oracion in oraciones:
            archivo.write(" ".join(oracion) + "\n")


def _leer_y_dividir(argumentos):
    """Worker for parallel, independent per-document tokenization."""
    ruta, p_train, p_val, quitar_encabezados = argumentos
    with open(ruta, encoding="utf-8-sig") as archivo:
        oraciones = tokenizar(archivo.read(), quitar_encabezados)
    return dividir_corpus(oraciones, p_train, p_val)


def _procesar_documentos(rutas, p_train, p_val, quitar_encabezados):
    argumentos = [
        (str(ruta), p_train, p_val, quitar_encabezados)
        for ruta in rutas
    ]
    if len(argumentos) < 2:
        return [_leer_y_dividir(argumento) for argumento in argumentos]

    max_workers = min(len(argumentos), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(_leer_y_dividir, argumentos))


def _guardar_corpus(train, val, test, carpeta, libros=None):
    carpeta.mkdir(parents=True, exist_ok=True)
    guardar_oraciones(carpeta / "train.txt", train)
    guardar_oraciones(carpeta / "val.txt", val)
    guardar_oraciones(carpeta / "test.txt", test)

    resultado = estadisticas(train, val, test)
    if libros is not None:
        resultado["libros"] = [Path(ruta).name for ruta in libros]
    with open(carpeta / "estadisticas.json", "w", encoding="utf-8") as archivo:
        json.dump(resultado, archivo, ensure_ascii=False, indent=2)
    return resultado


def procesar_archivo(ruta, salida=DEFAULT_OUTPUT_DIR, p_train=0.8, p_val=0.1,
                     quitar_encabezados=True):
    """Process one document into its own output directory."""
    ruta = Path(ruta)
    stats = procesar_combinado(
        [ruta], salida, ruta.stem, p_train, p_val, quitar_encabezados
    )
    stats.pop("libros", None)
    carpeta = Path(salida) / ruta.stem
    stats_path = carpeta / "estadisticas.json"
    with open(stats_path, "w", encoding="utf-8") as archivo:
        json.dump(stats, archivo, ensure_ascii=False, indent=2)
    return stats


def procesar_combinado(rutas, salida=DEFAULT_OUTPUT_DIR, nombre="corpus",
                       p_train=0.8, p_val=0.1, quitar_encabezados=True):
    """Process documents together, splitting each before combining subsets."""
    rutas = [Path(ruta) for ruta in rutas]
    if not rutas:
        raise ValueError("At least one input .txt file is required")
    for ruta in rutas:
        if ruta.suffix.lower() != ".txt":
            raise ValueError("Input files must use the .txt extension: {}".format(ruta))
        if not ruta.is_file():
            raise FileNotFoundError("Input file does not exist: {}".format(ruta))

    partes_por_libro = _procesar_documentos(
        rutas, p_train, p_val, quitar_encabezados
    )
    train, val, test = [], [], []
    for partes in partes_por_libro:
        train.extend(partes[0])
        val.extend(partes[1])
        test.extend(partes[2])

    return _guardar_corpus(
        train, val, test, Path(salida) / nombre, rutas
    )


def _procesar_archivo_worker(argumentos):
    ruta, salida, p_train, p_val, quitar_encabezados = argumentos
    ruta = Path(ruta)
    stats = procesar_archivo(
        ruta, salida, p_train, p_val, quitar_encabezados
    )
    return ruta.stem, stats


def procesar_corpus(rutas=None, salida=DEFAULT_OUTPUT_DIR, p_train=0.8,
                    p_val=0.1, quitar_encabezados=True):
    """Process each input document independently, in parallel when possible.

    With no paths, process every .txt file in default_input/. Each document
    gets its own output folder named after its file.
    """
    if rutas is None:
        rutas = sorted(
            DEFAULT_INPUT_DIR.glob("*.txt"),
            key=lambda ruta: ruta.name.lower(),
        )
    elif isinstance(rutas, (str, os.PathLike)):
        rutas = [rutas]
    rutas = [Path(ruta) for ruta in rutas]
    if not rutas:
        raise ValueError("No input .txt files found")

    nombres = [ruta.stem for ruta in rutas]
    if len(nombres) != len(set(nombres)):
        raise ValueError("Input files must have unique names without extensions")

    argumentos = [
        (
            str(ruta), str(salida), p_train, p_val,
            quitar_encabezados,
        )
        for ruta in rutas
    ]
    if len(argumentos) == 1:
        resultados = [_procesar_archivo_worker(argumentos[0])]
    else:
        max_workers = min(len(argumentos), os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            resultados = list(executor.map(_procesar_archivo_worker, argumentos))
    return dict(resultados)


def _pruebas():
    s, e = INICIO, FIN

    def tk(texto):
        return tokenizar(texto, quitar_encabezados=False)

    assert tk("") == []
    assert tk("Hola, mundo.") == [[s, "hola", ",", "mundo", ".", e]]
    assert tk("sin punto final") == [[s, "sin", "punto", "final", e]]
    assert tokenizar(
        "una frase larga que no termina con punto y tiene muchas palabras"
    ) != []
    assert tk("¿Qué?! Hola.") == [
        [s, "¿", "qué", "?", "!", e],
        [s, "hola", ".", e],
    ]
    assert tk("Don't stop 3.14 y 1,5")[0][1:-1] == [
        "don't", "stop", "3.14", "y", "1,5"
    ]
    assert tk("-Camelot-respondió.")[0][1:-1] == [
        "-", "camelot", "-", "respondió", "."
    ]
    assert tk('Dijo "sí." Luego se fue.') == [
        [s, "dijo", '"', "sí", ".", '"', e],
        [s, "luego", "se", "fue", ".", e],
    ]
    assert tk("-¿Bridgeport? -pregunté.") == [
        [s, "-", "¿", "bridgeport", "?", "-", "pregunté", ".", e]
    ]
    assert tk("Pero… no sé.") == [[s, "pero", "…", "no", "sé", ".", e]]
    assert tk("Nosotros..., bueno.") == [
        [s, "nosotros", "…", ",", "bueno", ".", e]
    ]
    assert len(tk("Ya lo sé… Mañana vuelvo.")) == 2
    assert len(tk("Vino el sr. pérez ayer.")) == 1
    assert len(tk("Primer texto\n\nSegundo texto.")) == 2
    assert tokenizar("PRIMERA PARTE\n\nI\n\nHola.") == [[s, "hola", ".", e]]
    assert len(tk("PRIMERA PARTE\n\nI\n\nHola.")) == 3
    assert tokenizar("-Sí\n\nHola.")[0][1:-1] == ["-", "sí"]
    assert tokenizar("Hola, ¿cómo estás?\n\nBien.")[1][1:-1] == ["bien", "."]
    assert tk("hola\nmundo.") == [[s, "hola", "mundo", ".", e]]

    oraciones = [[s, str(i), e] for i in range(10)]
    train, val, test = dividir_corpus(oraciones)
    assert (len(train), len(val), len(test)) == (8, 1, 1)
    assert train + val + test == oraciones

    import tempfile

    with tempfile.TemporaryDirectory() as directorio:
        rutas = []
        for palabra in ("uno", "dos"):
            ruta = Path(directorio) / (palabra + ".txt")
            with open(ruta, "w", encoding="utf-8") as archivo:
                archivo.write("\n".join(
                    "{} frase numero {}{} aqui.".format(
                        palabra.capitalize(), palabra, indice
                    )
                    for indice in range(10)
                ))
            rutas.append(ruta)
        procesar_combinado(rutas, directorio, "mix")

        def lineas(nombre):
            with open(
                Path(directorio) / "mix" / nombre, encoding="utf-8"
            ) as archivo:
                return archivo.read().splitlines()

        assert (
            len(lineas("train.txt")),
            len(lineas("val.txt")),
            len(lineas("test.txt")),
        ) == (16, 2, 2)
        assert "uno9" in lineas("test.txt")[0]
        assert not (Path(directorio) / "mix" / "vocabulario.json").exists()

        independientes = []
        for nombre, contenido in (
            ("libro_a", "Alfa alfa alfa.\n\n" * 10),
            ("libro_b", "Beta beta beta.\n\n" * 10),
        ):
            ruta = Path(directorio) / (nombre + ".txt")
            ruta.write_text(contenido, encoding="utf-8")
            independientes.append(ruta)
        stats = procesar_corpus(
            independientes, Path(directorio) / "separados"
        )
        assert set(stats) == {"libro_a", "libro_b"}
        for nombre, token_esperado in (("libro_a", "alfa"), ("libro_b", "beta")):
            carpeta = Path(directorio) / "separados" / nombre
            assert token_esperado in (carpeta / "train.txt").read_text(
                encoding="utf-8"
            )
            assert not (carpeta / "vocabulario.json").exists()
    print("Todas las pruebas pasaron.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Tokenize text files and prepare corpus splits."
    )
    parser.add_argument(
        "archivos", nargs="*", help="Input .txt files; defaults to default_input/"
    )
    parser.add_argument(
        "--salida", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="Output directory (default: tokenization/output/)"
    )
    parser.add_argument(
        "--combinar", metavar="NOMBRE",
        help="Explicitly combine all input documents into one corpus"
    )
    parser.add_argument(
        "--conservar-encabezados", action="store_true",
        help="Keep titles and chapter numbering"
    )
    parser.add_argument("--test", action="store_true", help="Run tokenizer tests")
    args = parser.parse_args(argv)

    if args.test:
        _pruebas()
        return

    rutas = []
    for patron in args.archivos:
        rutas.extend(
            sorted(glob.glob(patron), key=str.lower)
            if glob.has_magic(patron) else [patron]
        )
    rutas = [ruta for ruta in rutas if str(ruta).lower().endswith(".txt")]
    if args.archivos and not rutas:
        parser.error("No input .txt files found")
    quitar_encabezados = not args.conservar_encabezados
    if args.combinar:
        if not rutas:
            rutas = sorted(
                DEFAULT_INPUT_DIR.glob("*.txt"),
                key=lambda ruta: ruta.name.lower(),
            )
        resultado = procesar_combinado(
            rutas, args.salida, args.combinar,
            quitar_encabezados=quitar_encabezados,
        )
        stats = {args.combinar: resultado}
    else:
        stats = procesar_corpus(
            rutas or None,
            salida=args.salida,
            quitar_encabezados=quitar_encabezados,
        )
    for nombre, resultado in stats.items():
        print("{}: {}".format(nombre, json.dumps(resultado, ensure_ascii=False)))


if __name__ == "__main__":
    main()
