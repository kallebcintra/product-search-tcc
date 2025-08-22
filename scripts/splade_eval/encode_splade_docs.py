import os
import json
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForMaskedLM
import argparse

def parse_args():
    p = argparse.ArgumentParser(description="Encode SPLADE in batches, resume where left off")
    p.add_argument('--input-jsonl',  required=True,
                   help='JSONL de produtos (id, contents)')
    p.add_argument('--output-jsonl', required=True,
                   help='JSONL onde gravar vetores (id, vector)')
    p.add_argument('--max-docs', type=int, default=None,
                   help='Máximo de novos docs a processar neste run')
    return p.parse_args()

def main():
    args = parse_args()

    # -------- diretórios --------
    input_jsonl  = args.input_jsonl
    output_jsonl = args.output_jsonl

    # -------- carrega já processados --------
    processed = set()
    if os.path.exists(output_jsonl):
        with open(output_jsonl, 'r', encoding='utf-8') as fin:
            for line in fin:
                try:
                    processed.add(json.loads(line)['id'])
                except:
                    continue
    
    print(f"→ Já gravados: {len(processed)} vetores")

    # -------- setup modelo --------
    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained('naver/splade_v2_distil')
    model     = AutoModelForMaskedLM.from_pretrained('naver/splade_v2_distil').to(device)
    model.eval()

    # -------- encoding incremental --------
    new_count = 0
    with open(input_jsonl, 'r', encoding='utf-8') as fin, \
         open(output_jsonl, 'a', encoding='utf-8')  as fout:
        for line in tqdm(fin, desc='Encoding docs'):
            doc = json.loads(line)
            doc_id = doc['id']
            if doc_id in processed:
                continue

            # se atingimos o limite, paramos
            if args.max_docs is not None and new_count >= args.max_docs:
                break

            contents = doc['contents']
            # inferência SPLADE
            inputs = tokenizer(contents,
                               return_tensors='pt',
                               truncation=True,
                               max_length=512)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                logits     = model(**inputs).logits
                activation = torch.relu(logits)
                activation = torch.log1p(activation)
                sparse_vec = activation.max(dim=1).values.squeeze(0).cpu().numpy()

            idxs = np.where(sparse_vec > 0)[0]
            vector = { str(int(i)): int(sparse_vec[i]*100) for i in idxs }

            fout.write(json.dumps({'id': doc_id, 'vector': vector}, 
                                  ensure_ascii=False) + '\n')
            
            processed.add(doc_id)
            new_count += 1

    print(f"→ Novos vetores gravados nesta execução: {new_count}")
    print(f"→ Total acumulado: {len(processed)}")

if __name__ == '__main__':
    main()
