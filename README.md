# System wspomagania analizy rynku pracy

Praca inżynierska (Informatyka, s21382).  
Promotor: mgr inż. Piotr Kojałowicz.

## 1. Cel projektu
Celem projektu jest eksperymentalna ocena, czy wstępne oczyszczenie ogłoszeń o pracę IT (HTML -> JSON) przez model LLM poprawia trafność wyszukiwania w architekturze RAG (**Structured RAG**) w porównaniu z wyszukiwaniem leksykalnym (**BM25**) oraz wyszukiwaniem wektorowym na surowym tekście (**Naive RAG**).

## 2. Instalacja środowiska
Wymagany Python 3.11+ oraz (dla wariantu lokalnego) zainstalowana usługa [Ollama](https://ollama.com/).

~~~bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
~~~

Dla lokalnego modelu LLM:
~~~bash
ollama pull qwen2.5:7b
~~~
W przypadku użycia chmurowego API skopiuj `.env.example` do `.env` i uzupełnij `LLM_API_KEY`.

## 3. Etapy potoku
1. **Dane surowe (`data/raw/`):** zamrożony zrzut ofert z publicznego REST API Jobicy (`raw_offers.json`) po deduplikacji po URL.
2. **Wspólne czyszczenie (`data/interim/`):** dekodowanie encji HTML, usunięcie tagów i nadmiarowych spacji.
3. **Indeksowanie i ekstrakcja (`data/processed/`, `models/`):**
   - **BM25:** tokenizacja i małe litery,
   - **Naive RAG:** podział tekstu na fragmenty i wektoryzacja,
   - **Structured RAG:** ekstrakcja wymagań do JSON (LLM + walidacja Pydantic), normalizacja nazw technologii i wektoryzacja samych wymagań.
4. **Ewaluacja (`reports/runs/`):** uruchomienie zapytań testowych, zapis wyników Top-5 oraz obliczenie metryk `NDCG@5`, `NDCG@10`, `MRR`, `F1-score` i testu Wilcoxona.

## 4. Uruchomienie krok po kroku
Wszystkie parametry sterowane są z poziomu `config/config.yaml`.

~~~bash
# 1. Wspólne czyszczenie HTML
python scripts/run_preprocessing.py --config config/config.yaml

# 2. Budowa indeksów bazowych (BM25, Naive RAG) oraz ekstrakcja Structured RAG
python scripts/run_indexing.py --config config/config.yaml

# 3. Ewaluacja i odtworzenie wyników
python scripts/run_evaluation.py --config config/config.yaml
~~~

## 5. Oczekiwane wyniki
Każde uruchomienie tworzy w `reports/runs/` osobny katalog ze znacznikiem czasu zawierający:
- identyfikator commita Git oraz kopię użytego `config.yaml`,
- obliczone metryki (`NDCG@5`, `NDCG@10`, `MRR`, `F1-score`, odsetek poprawnych JSON-ów),
- listy wyników Top-5 oraz logi walidacji Pydantic.