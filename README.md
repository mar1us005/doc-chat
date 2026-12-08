# Doc Chat: întrebări despre documentele firmei, cu răspunsuri care arată sursa

Încarci regulamente, contracte, politici sau manuale (PDF, TXT, MD) și pui întrebări în limba română. Primești un
răspuns scurt, cu trimitere la documentul și pagina din care vine. Dacă răspunsul nu există în documente, aplicația
spune asta și nu inventează nimic.

Pasajele se găsesc în trei feluri, ales cu `DOC_CHAT_SEARCH`:

- **bm25** (implicit): după cuvintele comune, cu BM25 scris de la zero pentru limba română.
- **vector**: după sens, cu embeddings calculate local și o bază vectorială (SQLite + sqlite-vec).
- **hybrid**: ambele liste combinate cu Reciprocal Rank Fusion. Găsește și întrebările formulate altfel decât în
  document („Ce fac dacă sunt bolnav?” → „Concediul medical se anunță…”).

Răspunsul se formulează în două moduri:

- **Fără AI:** găsește fragmentele potrivite cu BM25 și răspunde cu propozițiile cele mai relevante din ele, citate ca [1], [2].
- **Cu AI (Claude):** când e setată `ANTHROPIC_API_KEY`, modelul formulează răspunsul doar din fragmentele găsite și
  citează fiecare afirmație.

**Stack:** Python 3.11+ · FastAPI · BM25 scris de la zero · embeddings (fastembed, model multilingv local) · sqlite-vec · pypdf · httpx · pytest · Docker · GitHub Actions

## Cum funcționează (RAG)

```text
document ──► text pe pagini ──► fragmente (~900 caractere, cu suprapunere) ──► index BM25 (salvat în data/index.json)
întrebare ──► căutare BM25 ──► fragmentele cele mai bune ──► răspuns (extractiv sau Claude) + surse
```

- Căutarea ignoră diacriticele („garantie” găsește „garanția”), cuvintele de legătură și terminațiile simple
  („zilele” găsește „zile”).
- Fragmentele păstrează documentul și pagina, ca sursa să poată fi verificată.
- Sub un prag de relevanță, răspunsul este „Nu am găsit răspunsul în documentele încărcate.”

## Pornire

```bash
python -m venv .venv && source .venv/bin/activate   # pe Windows: .venv\Scripts\activate
pip install -e ".[dev]"
uvicorn doc_chat.app:app --reload
```

Deschide http://127.0.0.1:8000, adaugă documentele din `samples/` și întreabă, de exemplu:

- „Câte zile de concediu am?”
- „Cât durează garanția la mouse?”
- „În cât timp primesc banii înapoi la retur?”

Pentru răspunsuri formulate de AI: `export ANTHROPIC_API_KEY=...`

### Din linia de comandă

```bash
doc-chat add samples/*.md
doc-chat ask "Pot să lucrez de acasă?"
```

### API

| Metodă | Adresă | Ce face |
|---|---|---|
| `GET` | `/api/documents` | documentele din index |
| `POST` | `/api/documents` | încarcă fișiere (încărcarea unui fișier cu același nume îl înlocuiește) |
| `DELETE` | `/api/documents/{nume}` | scoate un document |
| `POST` | `/api/ask` | `{"question": "..."}` → răspuns, mod și surse |

## Căutarea semantică (embeddings și bază vectorială)

```bash
pip install -e ".[semantic]"
export DOC_CHAT_SEARCH=hybrid        # sau vector
doc-chat add samples/*.md
doc-chat ask "Ce fac dacă sunt bolnav și nu pot veni la serviciu?"
```

- **Embeddings locale:** modelul `paraphrase-multilingual-MiniLM-L12-v2` (384 de dimensiuni, înțelege româna) rulează
  pe procesor, prin ONNX Runtime. Se descarcă o singură dată; textul documentelor nu este trimis niciunui serviciu extern.
- **Baza vectorială:** fiecare fragment și vectorul lui stau în `data/vectors.sqlite3`; căutarea vecinilor după
  distanța cosinus o face extensia sqlite-vec. Dacă schimbi modelul, vectorii vechi sunt șterși și refăcuți.
- **Hibrid:** BM25 prinde termenii exacți (sume, coduri, nume), vectorii prind parafrazele; Reciprocal Rank Fusion
  pune sus pasajele găsite bine de oricare dintre ele.
- **Praguri de relevanță:** BM25 ≥ 1,0 și similaritate ≥ 0,35 (`DOC_CHAT_MIN_SIMILARITY`). Sub prag, aplicația spune
  că nu a găsit răspunsul, în loc să ghicească.

## Evaluare

`eval/questions.jsonl` are 28 de întrebări pe cele 4 documente demonstrative: 10 cu aceleași cuvinte ca în text,
14 formulate altfel și 4 la care documentele nu au răspuns. Pentru fiecare se știe pasajul corect.

```bash
doc-chat --data /tmp/eval add samples/*.md
doc-chat --data /tmp/eval eval eval/questions.jsonl --modes bm25,vector,hybrid
```

Rezultatul din CI, cu modelul real:

| căutare | hit@1 | hit@3 | MRR | refuzuri corecte |
|---|---|---|---|---|
| bm25 | 62% | 83% | 0,72 | 100% |
| vector | 75% | 88% | 0,81 | 100% |
| hybrid | 75% | 100% | 0,87 | 100% |

hit@1 / hit@3: pasajul corect e primul / între primele trei. MRR: media lui 1/poziție. Refuzuri: întrebările fără
răspuns la care aplicația nu a returnat nimic. Setul e mic, iar pragul de 0,35 a fost ales pe el (întrebările fără
răspuns ajung la cel mult 0,30), deci cifrele arată direcția, nu o garanție pentru alte documente.

## Pornire cu Docker

```bash
docker compose up --build
```

Aplicația pornește pe http://localhost:8000. Imaginea rulează cu un utilizator fără drepturi de administrator și are verificare de sănătate (healthcheck). Imaginea folosește căutarea hibridă și are modelul de embeddings inclus, deci merge și fără internet. Documentele încărcate și vectorii se păstrează în volumul `data`. Pentru răspunsuri formulate de AI, pune `ANTHROPIC_API_KEY` în mediu înainte de pornire; fără cheie, aplicația răspunde cu fragmentele găsite.

## Structura

```text
src/doc_chat/
  documents.py  citirea PDF/TXT/MD și împărțirea în fragmente, cu pagina
  search.py     BM25 și normalizarea textului românesc
  embeddings.py embeddings calculate local (fastembed)
  vectors.py    baza vectorială în SQLite cu sqlite-vec
  retrieval.py  căutarea bm25, vector și hibridă (Reciprocal Rank Fusion), cu praguri
  evaluate.py   hit@1, hit@3, MRR și refuzuri pe un set de întrebări
  answer.py     răspunsul extractiv sau cu Claude, mereu cu surse
  store.py      biblioteca de documente: indexul BM25 și vectorii, ținuți la zi împreună
  app.py        aplicația web și pagina de chat
  cli.py        linia de comandă
eval/           întrebările de evaluare
tests/          teste: căutare, răspunsuri, pagini PDF, AI simulat, baza vectorială, fuziune, API, CLI;
                test_real_model.py rulează cu modelul real (în CI)
```

## Teste

```bash
pytest -q
ruff check src tests
```

---

**English:** A small RAG app: documents are chunked with page metadata and retrieved with a from-scratch BM25 tuned for
Romanian, local multilingual embeddings stored in a SQLite vector database (sqlite-vec), or a hybrid of both merged
with Reciprocal Rank Fusion. Answers are extractive or written by Claude from the retrieved passages only, always with
citations. Includes a retrieval evaluation (hit@k, MRR, refusals) run in CI with the real model: hybrid search reaches
100% hit@3 vs 83% for BM25 on the demo set. FastAPI web UI, REST API, CLI, Docker.

Autor: **Dicusară Marius** · Licență: [MIT](LICENSE)
