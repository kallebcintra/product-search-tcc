import os
import time
import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.metrics import ndcg_score
from pyserini.search.lucene import LuceneSearcher

def load_dataframe():
    """
    Carrega e prepara o DataFrame de teste exatamente
    como você fazia no Colab.
    """
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, '..'))
    data_dir     = os.path.join(project_root, 'data', 'shopping_queries_dataset')

    examples_pq = os.path.join(data_dir, 'shopping_queries_dataset_examples.parquet')
    products_pq = os.path.join(data_dir, 'shopping_queries_dataset_products.parquet')

    df_ex = pd.read_parquet(examples_pq)
    df_pr = pd.read_parquet(products_pq)

    df = pd.merge(
        df_ex,
        df_pr,
        how = 'left',
        left_on = ['product_locale', 'product_id'],
        right_on = ['product_locale', 'product_id']
    )
    df = df[df['product_locale'].str.lower() == 'us']
    df = df[df['small_version'] == 1]
    df_test = df[df['split'] == 'test'].copy()

    # 3) Conteúdo
    df_test['contents'] = (
        df_test['product_title'].fillna('') + '. ' +
        df_test['product_description'].fillna('')
    )
    df_test = df_test[df_test['contents'].str.strip() != '']

    return df_test


def build_ground_truths(df_test):
    """
    Cria os dicionários:
      query_product_map[query] = [pid1, pid2, ...]
      query_label_map[query][pid] = esci_label
    """
    q2p = defaultdict(list)
    q2l = defaultdict(dict)

    for _, row in df_test.iterrows():
        q = row['query']
        pid = str(row['product_id'])
        q2p[q].append(pid)
        q2l[q][pid] = row['esci_label']
    
    return q2p, q2l


def eval_bm25(ndcg_k=40):
    # 1) Carrega dados e ground truth
    df_test = load_dataframe()
    query_product_map, query_label_map = build_ground_truths(df_test)

    # 2) Configura o Searcher
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, '..'))
    index_dir    = os.path.join(project_root, 'indexes', 'amazon_us_bm25')
    searcher = LuceneSearcher(index_dir)
    searcher.set_bm25(1.2, 0.75)

    # 3) Map de gains
    gain_map = {
        "E":1.0, 
        "S":0.1, 
        "C":0.01, 
        "I":0.0
    }

    ndcg_scores = []
    recall_scores = []
    latencies   = []

    # 4) Loop de queries
    for query, gold_pids in query_product_map.items():

        start_time = time.perf_counter()
        hits = searcher.search(query, ndcg_k)
        end_time = time.perf_counter()

        # Se a consulta retornar menos de dois documentos, pular.
        if len(hits) < 2:
            continue

        # Converte para milissegundos
        latency = (end_time - start_time) * 1000.0
        latencies.append(latency)

        # y_true e y_score
        y_true = [gain_map[ query_label_map[query].get(h.docid, "I") ] 
                  for h in hits]
        y_score = [h.score for h in hits]

        # nDCG
        ndcg = ndcg_score([y_true], [y_score], k = ndcg_k)
        ndcg_scores.append(ndcg)

        # Recall@k - Melhorar e descomentar
        rel_set = {pid for pid,label in query_label_map[query].items()
                   if label in {"E","S","C"}}
        ret_set = {h.docid for h in hits}
        recall_at_k = len(rel_set & ret_set) / len(rel_set)
        recall_scores.append(recall_at_k)

    print(f"Mean nDCG@{ndcg_k}:  {np.mean(ndcg_scores):.4f}")
    print(f"Mean Recall@{ndcg_k}: {np.mean(recall_scores):.4f}")
    print(f"Mean Latency (miliseconds): {np.mean(latencies):.2f}")



if __name__ == '__main__':
    eval_bm25(ndcg_k=40)
