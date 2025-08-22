import os
import subprocess
import sys

def main():
    # Definindo os caminhos
    script_dir = os.path.dirname(os.path.abspath(__file__), '..')
    project_root = os.path.abspath(os.path.join(script_dir, '..'))
    jsonl_dir = os.path.join(project_root, 'data', 'jsonl_splade_2000')
    print(jsonl_dir)
    index_dir = os.path.join(project_root, 'indexes', 'amazon_us_splade_2000')
    os.makedirs(index_dir, exist_ok=True)

    # Montando o comando usando para criação do Índice
    cmd = [
        sys.executable,
        '-m', 'pyserini.index.lucene',
        '--collection', 'JsonVectorCollection',
        '--input',       jsonl_dir,
        '--index',       index_dir,
        '--generator',   'DefaultLuceneDocumentGenerator',
        '--threads',     '6',
        '--storePositions',
        '--impact',
        '--pretokenized'
    ]

    print('Rodando:', ' '.join(cmd))
    subprocess.run(cmd, check=True)
    print('Índice Splade criado em:', index_dir)

if __name__ == '__main__':
    main()
