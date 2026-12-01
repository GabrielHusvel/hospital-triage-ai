# 🏥 ESI-AI | Triagem Hospitalar Inteligente & Gestão de Capacidade

Sistema web completo para classificação de risco em Pronto-Socorro (protocolo **ESI 1–5**) e planejamento operacional de leitos e escalas médicas, desenvolvido com **Python, LightGBM, NLP (TF-IDF + SVD), SHAP, Streamlit e Docker**.

## Arquitetura do Projeto

- **`src/features.py`**: Engenharia de atributos clínicos com tratamento de ausência informativa (**MNAR**), cálculo de índices hemodinâmicos (*Shock Index*, Pressão Arterial Média, *Red Flags*), agregação de 25 comorbidades (`hx_*`) e vetorização semântica das queixas principais.
- **`src/train.py`**: Treinamento multiclasse com validação cruzada estratificada (5-fold), avaliação por *Quadratic Weighted Kappa* (QWK) e calibração hierárquica de limiares para minimizar **subtriagem crítica** em pacientes ESI 1 e ESI 2.
- **`app.py`**: Interface web interativa dividida em três módulos:
  1. **Triagem Clínica em Tempo Real**: Classificação imediata com explicabilidade individual via **SHAP Waterfall Plot**.
  2. **Gestão Hospitalar & Capacidade**: Sazonalidade de demanda, impacto global das 25 comorbidades (**SHAP Summary**) e simulador de ocupação de leitos e dimensionamento médico.
  3. **Triagem em Lote**: Processamento de coortes completas e exportação de `submission.csv`.

## Como Executar com Docker

1. Insira os arquivos `train.csv`, `test.csv`, `chief_complaints.csv` e `patient_history.csv` (base *Laitinen-Fredriksson Foundation*) na pasta `data/`. *(Caso a pasta esteja vazia, o sistema gera automaticamente uma base sintética de demonstração no primeiro boot.)*
2. Suba o container:
   ```bash
   docker-compose up --build -d