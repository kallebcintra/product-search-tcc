import os
import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForMaskedLM

def main():
    
    # ---------- Configurações de Caminhos ----------
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    input_jsonl  = os.path.join(project_root, 'data', 'jsonl', 'amazon_collection_us.jsonl')
    output_dir   = os.path.join(project_root, 'data', 'jsonl_splade_2000')
    os.makedirs(output_dir, exist_ok=True)
    output_jsonl = os.path.join(output_dir, 'amazon_collection_us_splade_2000.jsonl')
    queries_file = os.path.join(output_dir, 'queries_test_2000.jsonl')


    # ---------- Carrega dados de exemplo e produtos e monta um Dataframe ----------

    examples_pq = os.path.join(project_root, 'data', 'shopping_queries_dataset',
                               'shopping_queries_dataset_examples.parquet')
    products_pq = os.path.join(project_root, 'data', 'shopping_queries_dataset',
                               'shopping_queries_dataset_products.parquet')

    df_ex = pd.read_parquet(examples_pq)
    df_pr = pd.read_parquet(products_pq)

    # Preparando o dataframe
    df_all = pd.merge(
        df_ex, 
        df_pr,
        how = 'left',
        left_on = ['product_locale', 'product_id'],
        right_on = ['product_locale', 'product_id']
    )

    df_filtered = df_all[df_all['product_locale'].str.lower() == 'us']

    df_task1 = df_filtered[df_filtered["small_version"] == 1].copy()

    df_test = df_task1[df_task1["split"] == "test"].copy()


    # ---------- Seleciona um total de produtos escolhidos e armazena suas queries em um queries_file ----------
    queries = []
    total_products = 0

    for (qid, qtext), group in df_test.groupby(['query_id', 'query'], sort=False):

        if total_products >= 1000:
            break

        rec = {
            "id": str(qid),
            "text": qtext,
            "relevant": []
        }

        for row in group.itertuples(index=False):
            # mesma lógica para cada produto
            rec["relevant"].append({
                "pid": row.product_id,
                "label": row.esci_label
            })
            total_products += 1

            if total_products >= 1000:
                break

        queries.append(rec)

    with open(queries_file, "w", encoding="utf-8") as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)

    print(f"Geramos {len(queries)} queries e um total de {total_products} produtos.")


    # ---------- Pegando Ids dos produtos presentes em amazon_collection_us.jsonl a serem vetorizados ----------
    selected_ids = set()

    with open(queries_file, "r", encoding="utf-8") as fq:
        queries = json.load(fq)

    for q in queries:
        for relevant_product in q["relevant"]:
            selected_ids.add(relevant_product["pid"])

    print(f"Total de produtos únicos a vetorizar para o SPLADE: {len(selected_ids)}")


    # ---------- Carrega modelo SPLADE ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # uso somente CPU
    tokenizer = AutoTokenizer.from_pretrained('naver/splade_v2_distil')
    model     = AutoModelForMaskedLM.from_pretrained('naver/splade_v2_distil').to(device)
    model.eval()


    # ---------- Gera vetores SPLADE e grava JSONL ----------
    with open(input_jsonl, 'r', encoding='utf-8') as fin, \
     open(output_jsonl, 'w', encoding='utf-8') as fout:

        for line in tqdm(fin, desc="Encode SPLADE produtos"):
            doc = json.loads(line)

            pid = doc.get("id")
            if pid not in selected_ids:
                continue

            text = doc.get("contents", "")

            # tokeniza + gera logits
            inputs = tokenizer(
                text, 
                return_tensors="pt", 
                truncation=True, 
                max_length=512
            )
            
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                logits     = model(**inputs).logits
                activation = torch.relu(logits)
                activation = torch.log1p(activation)
                # max pooling sobre a dimensão dos tokens
                sparse_vec = activation.max(dim=1).values.squeeze(0).cpu().numpy()

            # conserva somente dimensões não-zero e quantiza
            idxs   = np.where(sparse_vec > 0)[0]
            vector = {str(int(i)): int(sparse_vec[i] * 100) for i in idxs}

            # escreve uma linha JSONL
            fout.write(json.dumps({"id": pid, "vector": vector}, ensure_ascii=False) + "\n")

        print(f"→ Vetores SPLADE gravados em: {output_jsonl}")
    

if __name__ == '__main__':
    main()
