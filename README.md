# LIBS_TCC

Código, dados e resultados usados no TCC *Classificação de cafés por espectroscopia LIBS:
um estudo experimental para identificação de adulterações com aprendizado de máquina*
(laser de 266 nm, 3 classes: Arábica, Robusta e Arábica adulterado).

## Estrutura

```
dataset/dataset_adulterados.dat          espectros LIBS (21 amostras, 2.100 espectros)
src/                                     funções de pré-processamento, modelos, treino e avaliação
notebooks/
  nested_cv.ipynb                        validação cruzada aninhada dos 29 pipelines + teste final
  figuras_espectros.ipynb                gera as Figuras 12 e 13 (médias espectrais)
  figuras_matrizes.ipynb                 gera as Figuras 14, 15 e 16 (matrizes de confusão)
Figuras/                                 imagens usadas no TCC
temp/plots_groupkfold/laser266_nested/   resultados (JSON, tabelas CSV, matrizes de confusão de cada pipeline)
temp/models_groupkfold/laser266_nested/  modelo final treinado (.joblib)
environment.yml                          ambiente conda completo usado no projeto
```

## Correspondência com o TCC

| TCC | Arquivo |
|---|---|
| Tabela 5 e Tabela 6 | `temp/plots_groupkfold/laser266_nested/nested_cv_tabela.csv` |
| Tabela 7 | `metricas_por_classe_cv.csv` e `metricas_por_classe_teste.csv` |
| Figura 12 (espectros médios) | `Figuras/fig12_medias_espectrais.png` |
| Figura 13 (diferenças entre médias) | `Figuras/fig13_diferencas_medias.png` |
| Figura 14 (soma das rodadas) | `Figuras/fig14_cm_soma_rodadas.png` |
| Figura 15 (rodadas externas) | `Figuras/fig15_cm_rodadas.png` |
| Figura 16 (teste final) | `Figuras/fig16_cm_teste.png` |

Os nomes das amostras no dataset diferem dos usados no TCC. As amostras do teste final
(A10, C2 e R5 no TCC) são `Pilao_sample`, `Forte_1_4pc` e `R9_sample`.

## Como rodar

Ambiente: `conda env create -f environment.yml` (ambiente `LIBS`, gerado no Windows).
O mínimo necessário é Python 3.10 com scikit-learn 1.7.1, numpy 2.2.5, pandas 2.3.1,
scipy 1.15.3, matplotlib 3.10.0 e joblib 1.5.2.

1. `notebooks/nested_cv.ipynb`: rode as células em ordem. Com `resume=True`, os pipelines
   que já estão em `nested_cv_summary.json` são reaproveitados. Para refazer tudo do zero,
   apague `temp/plots_groupkfold/laser266_nested/nested_cv_summary.json`.
2. `notebooks/figuras_espectros.ipynb`: salva as Figuras 12 e 13 em `Figuras/`.
3. `notebooks/figuras_matrizes.ipynb`: salva as Figuras 14 a 16 em `Figuras/`. Depende dos
   JSON gerados no passo 1: refaz o ajuste de cada rodada externa com os hiperparâmetros
   salvos e confere as acurácias com as do JSON (cerca de 30 s).
