# PCA ICA e SOBI em EEG

Códigos e dados do experimento semissintético com EEG do artigo sobre condições de equivalência entre PCA geométrica e ICA/SOBI com imersão por atrasos.

## Arquivos

| Arquivo | Finalidade |
| --- | --- |
| `experimento_eeg.py` | Executa as comparações com EEG e gera os resultados locais. |
| `rotinas_sobi_utilizadas.py` | Rotinas de branqueamento e diagonalização conjunta por rotações de Jacobi. |
| `dados/EEG_all_epochs.npy` | Segmentos de EEG de referência do EEGdenoiseNet. |
| `dados/EOG_all_epochs.npy` | Segmentos de artefatos oculares utilizados na contaminação. |
| `dados/proveniencia.json` | URLs, revisão de origem e hashes SHA-256 dos dois arquivos de dados. |
| `dados/LICENSE` | Licença que acompanha os arquivos de origem. |

Os dois códigos Python foram copiados da versão revisada pela autora sem alteração. A documentação foi adaptada à seleção de arquivos desta versão.

## Executar

Ambiente registrado: Python 3.12, NumPy 2.3.5 e Matplotlib 3.11.2.

Abra um terminal na pasta do repositório e execute:

```powershell
python -m pip install numpy==2.3.5 matplotlib==3.11.2
python experimento_eeg.py
```

O script utiliza os arquivos em `dados/` e cria uma pasta local `resultados/` com tabelas, resumos, índices e figuras. Esses arquivos gerados não estão incluídos neste repositório. A execução pode levar alguns minutos e também regrava localmente a cópia das rotinas SOBI utilizada pelo experimento.

## Dados e protocolo

Os arquivos são provenientes do [EEGdenoiseNet](https://github.com/ncclabsustech/EEGdenoiseNet). Os dados de origem e seus hashes estão registrados em `dados/proveniencia.json`.

O protocolo principal utiliza 100 pares de segmentos de 512 amostras a 256 Hz, L = 12, posto 4 e SNR de potência de −5, 0 e 5 dB, com perturbação branca ou ocular. A sensibilidade utiliza L = 8 e 24 em 30 pares a 0 dB. A semente é 20261129. A seleção de componentes não utiliza a referência limpa.

O estudo é semissintético: segmentos reais de EEG recebem contaminação adicionada conhecida. A referência do benchmark já passou por processamento com ICA. Não se presume independência entre participantes nem validação clínica.
