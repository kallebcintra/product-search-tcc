# Script utilizado para calcular o tamanho médio dos documentos de produtos
import os
import json
from transformers import AutoTokenizer
from tqdm import tqdm

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
input_jsonl  = os.path.join(project_root, 'data', 'jsonl_bm25', 'amazon_collection_us_bm25.jsonl')

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")

lengths = []
with open(input_jsonl, 'r', encoding='utf-8') as fin:
    for line in tqdm(fin, desc="Calculando tamanhos"):
        data = json.loads(line)
        text = data['contents']
        toks = tokenizer.tokenize(text)
        lengths.append(len(toks))

import numpy as np
print(f"Documentos totais: {len(lengths)}")
print(f"Tamanho médio (tokens): {np.mean(lengths):.1f}")
print(f"Tamanho máximo (tokens): {np.max(lengths)}")
print(f"Tamanho 95%-percentil (tokens): {np.percentile(lengths, 95)}")
