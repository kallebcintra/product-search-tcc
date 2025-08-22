#!/usr/bin/env python
import os
import time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.metrics import ndcg_score
from transformers import AutoTokenizer, AutoModelForMaskedLM
from pyserini.search.lucene import LuceneImpactSearcher
from collections import defaultdict

# ==================== Configurações ====================
DEVICE     = torch.device('cpu')

# Diretórios de índice e dados
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
INDEX_DIR = os.path.join(PROJECT_ROOT, 'indexes', 'amazon_us_splade')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'shopping_queries_dataset')
MAX_RESULTS = 40
GAIN_MAP = {
    'E':1.0, 
    'S':0.1, 
    'C':0.01, 
    'I':0.0
}
MODEL_NAME = 'naver/splade_v2_distil'

# ==================== Funções Auxiliares ====================

def load_test_data():
    """
    Carrega o DataFrame de teste diretamente dos Parquets,
    filtra locale=us, small_version=1, split=test e retorna df.
    """
    ex_pq = os.path.join(DATA_DIR, 'shopping_queries_dataset_examples.parquet')
    pr_pq = os.path.join(DATA_DIR, 'shopping_queries_dataset_products.parquet')
    df_ex = pd.read_parquet(ex_pq)
    df_pr = pd.read_parquet(pr_pq)
    df = pd.merge(df_ex, df_pr,
                  on=['product_locale', 'product_id'], how='left')
    df_test = df[(df['product_locale'].str.lower()=='us') &
                 (df['small_version']==1) &
                 (df['split']=='test')].copy()
    # Monta campo contents para futuras análises, mesmo que não usado diretamente
    df_test['contents'] = (
        df_test['product_title'].fillna('') + '. ' +
        df_test['product_description'].fillna('')
    )
    df_test = df_test[df_test['contents'].str.strip()!='']
    return df_test


def build_queries_ground_truth(df_test):
    """
    Retorna:
      queries: list de tuples (query_id, query_text)
      q2l: dict[query_id][product_id] = esci_label
    """
    # Ground truth map
    q2l = defaultdict(dict)
    # Captura texto por query_id
    q_text = {}
    for _, row in df_test.iterrows():
        qid = str(row['query_id'])
        q_text[qid] = row['query']
        q2l[qid][str(row['product_id'])] = row['esci_label']
    # Lista de queries únicas
    queries = [(qid, q_text[qid]) for qid in q_text]
    return queries, q2l


def init_searcher_and_encoder():
    """
    Inicializa o encoder manual e o LuceneImpactSearcher.
    """
    # Encoder manual com transformers
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModelForMaskedLM.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()
    # Wrapper para LuceneImpactSearcher
    class QueryEncoder:
        def encode(self, text):
            inputs = tokenizer(
                text,
                return_tensors='pt',
                truncation=True,
                max_length=512
            )
            
            inputs = {k: v.to(DEVICE) for k,v in inputs.items()}

            with torch.no_grad():
                logits     = model(**inputs).logits
                activation = torch.relu(logits)
                activation = torch.log1p(activation)
                sparse_vec = activation.max(dim=1).values.squeeze(0).cpu().numpy()
            idxs = np.where(sparse_vec > 0)[0]

            return {str(int(i)): float(sparse_vec[i]) for i in idxs}
    
    query_encoder = QueryEncoder()
    searcher = LuceneImpactSearcher(INDEX_DIR, query_encoder)
    return searcher

# ==================== Pipeline de Avaliação ====================

def evaluate():
    # Carrega dados e ground truth
    df_test = load_test_data()
    queries, q2l = build_queries_ground_truth(df_test)

    # Inicia buscador
    searcher = init_searcher_and_encoder()
    
    ndcg_scores = []
    latencies = []

    # Loop de avaliação
    for qid, text in tqdm(queries, desc='Avaliação SPLADE completa'):

        start_time = time.perf_counter()
        hits = searcher.search(text, k=MAX_RESULTS)
        end_time = time.perf_counter()

        if len(hits) < 2:
            continue
        
        # Converte para milissegundos
        latency = (end_time - start_time) * 1000.0
        latencies.append(latency)
        
        # Prepara labels e scores
        rel_map = q2l[qid]
        y_true  = [GAIN_MAP.get(rel_map.get(hit.docid, 'I'), 0.0) for hit in hits]
        y_score = [hit.score for hit in hits]
        ndcg_scores.append(ndcg_score([y_true], [y_score], k=MAX_RESULTS))

    print(f"Mean nDCG@{MAX_RESULTS}: {np.mean(ndcg_scores):.4f}")
    print(f"Mean Latency (miliseconds): {np.mean(latencies):.2f}")

if __name__ == '__main__':
    evaluate()
