import os
import subprocess
import sys

def main():
    # Definindo os caminhos
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, '..'))
    jsonl_dir    = os.path.join(project_root, 'data', 'jsonl_bm25')
    index_dir    = os.path.join(project_root, 'indexes', 'amazon_us_bm25')
    os.makedirs(index_dir, exist_ok=True)

    # Montando o comando usando para criação do Índice
    cmd = [
        sys.executable,      # <-- garante usar o python do venv
        '-m', 'pyserini.index.lucene',
        '--collection', 'JsonCollection',
        '--input',       jsonl_dir,
        '--index',       index_dir,
        '--generator',   'DefaultLuceneDocumentGenerator',
        '--threads',     '6',
        '--storePositions',
        '--storeDocvectors',
        '--storeRaw'
    ]

    print('Rodando:', ' '.join(cmd))
    subprocess.run(cmd, check=True)
    print('Índice criado em:', index_dir)

if __name__ == '__main__':
    main()
