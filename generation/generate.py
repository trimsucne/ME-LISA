#!/usr/bin/env python3
"""
Generates the next word according to the context using linear interpolation smoothing.
It applies an smoothing or backoff technique for OOV words (TODO).
"""
from random import random
import json
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

def generate(wts:dict[int:float], probs_output_dir, base:str = "", lenght:int = 10, output_dir=OUTPUT_DIR):
    """Generate a .txt containing the brand new text

    Args:
        wts : Weight for each n-gram about to be used in format dict[int:float].

        For example {1:0.2, 2:0.8}.

        probs_output_dir : Path leading to the probability files.

        base : Base text to lengthen.

        length: Number of words about to generate

        output_dir: Where to leave the generated .txt

    """
    new_base = adapt_base(base)

    for _ in range(lenght):
        n = choose_gram(wts)
        base_size = len(new_base)
        #Debemos asegurarnos de que hay suficiente contexto para usar n
        while base_size < n-1:
            n -= 1
        prob_dict: dict = get_probs(n, probs_output_dir)

        options = get_options(n, prob_dict, new_base, probs_output_dir)
        print(options , n)
        #new_word = get_word(options)

        
def get_options(n, prob_dict:dict, new_base, probs_output_dir):

    context = repr(tuple(new_base[len(new_base)-n-1:]))

    options = prob_dict.get(context, None)

    while options is None:
        if n == 1:
            return prob_dict['tokens']
        n -= 1
        prob_dict: dict = get_probs(n, probs_output_dir)
        context = repr(tuple(new_base[len(new_base)-n-1:]))
        options = prob_dict.get(context, None)
        

    return options['tokens']
    

def get_probs(n, probs_output_dir):
    probs_output_dir = Path(probs_output_dir)
    
    ngram_file = probs_output_dir/ f"{n}-gram.json"
    if not ngram_file.is_file():
        raise FileNotFoundError(f"Missing {n}-gram file for {probs_output_dir.name} output dir.")
    
    with open(ngram_file, "r", encoding="utf-8") as file:
        return json.load(file)

def choose_gram(wts):
    u = random()
    acum = 0
    for ngram, prob in wts.items():
        acum += prob
        if acum >= u:
            return ngram
        

def adapt_base(base):
    if base == "":
        return ['S']

    #TODO: Tokenize the input so it can be used 

#generate()

if __name__ == "__main__":
    # diction = get_probs(10, r"C:\Users\santi\NoOneDrive\college\stocastic_modeling\Melisa\probabilities\output\probs")
    # print(diction)
    generate(
        {2: 0.5, 3:0.5},
        r"C:\Users\santi\NoOneDrive\college\stocastic_modeling\Melisa\probabilities\output\probs",
        lenght=1,
        )