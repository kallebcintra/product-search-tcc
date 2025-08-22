import os
import json
import pandas as pd

# Descobre automaticamente onde está a raiz do projeto
script_dir   = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..'))

# Monta os caminhos para os arquivos parquet
dataset_dir  = os.path.join(project_root, 'data', 'shopping_queries_dataset')
examples_pq  = os.path.join(dataset_dir, 'shopping_queries_dataset_examples.parquet')
products_pq  = os.path.join(dataset_dir, 'shopping_queries_dataset_products.parquet')

# DEBUG: confira antes de tentar ler
print("Procurando exemplos em:", examples_pq, " → existe?", os.path.exists(examples_pq))
print("Procurando produtos em:", products_pq, " → existe?", os.path.exists(products_pq))

df_examples = pd.read_parquet(examples_pq)
df_products = pd.read_parquet(products_pq)


# Fazendo merge para juntar exemplos e conjuntos
df_examples_products = pd.merge(
    df_examples,
    df_products,
    how = 'left',
    left_on = ['product_locale', 'product_id'],
    right_on = ['product_locale', 'product_id']
)

# Filtrando para somente as queries em inglês
df_filtered = df_examples_products[df_examples_products['product_locale'].str.lower() == 'us']

# Seleciona os dados para Task 1 (apenas os que possuem small_version == 1)
df_task1 = df_filtered[df_filtered["small_version"] == 1].copy()

# Selciona o dataset de teste
df_task1_test = df_task1[df_task1["split"] == "test"].copy()

# Cria um novo campo 'contents' combinando título e descrição
# df_task1_test.loc[:, 'contents'] = (
#     df_task1_test['product_title'].fillna('') + '. ' +
#     df_task1_test['product_description'].fillna('')
# )
df_task1_test.loc[:, 'contents'] = (
    df_task1_test['product_title'].fillna('').str.strip()        + '. ' +
    df_task1_test['product_description'].fillna('').str.strip()  + '. ' +
    df_task1_test['product_bullet_point'].fillna('').str.strip() + '. ' +
    df_task1_test['product_brand'].fillna('').str.strip()        + ' '  +
    df_task1_test['product_color'].fillna('').str.strip()
)

# Remove linhas sem conteúdo
df_task1_test = df_task1_test[df_task1_test['contents'].str.strip() != '']

# Defina o output_dir de maneira relativa
output_dir = os.path.join(project_root, 'data', 'jsonl_bm25')
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, 'amazon_collection_us_bm25.jsonl')

unique_products = set()

with open(output_path, 'w', encoding='utf-8') as f:
    print("starting...")
    for _, row in df_task1_test.iterrows():
        if row['product_id'] in unique_products:
            continue

        doc = {"id": str(row['product_id']), "contents": row['contents']}

        unique_products.add(row['product_id'])

        f.write(json.dumps(doc) + "\n")

print("JSONL gerado em:", output_path)
