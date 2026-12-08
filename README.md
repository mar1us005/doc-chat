# Doc Chat: întrebări despre documentele firmei, cu răspunsuri care arată sursa

Încarci regulamente, contracte, politici sau manuale (PDF, TXT, MD) și pui întrebări în limba română. Primești un
răspuns scurt, cu trimitere la documentul și pagina din care vine. Dacă răspunsul nu există în documente, aplicația
spune asta și nu inventează nimic.

Funcționează în două moduri:

- **Fără AI:** găsește fragmentele potrivite cu BM25 și răspunde cu propozițiile cele mai relevante din ele, citate ca [1], [2].
- **Cu AI (Claude):** când e setată `ANTHROPIC_API_KEY`, modelul formulează răspunsul doar din fragmentele găsite și
  citează fiecare afirmație.

**Stack:** Python 3.11+ · FastAPI · BM25 scris de la zero · pypdf · httpx · pytest · GitHub Actions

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

## Pornire cu Docker

```bash
docker compose up --build
```

Aplicația pornește pe http://localhost:8000. Imaginea rulează cu un utilizator fără drepturi de administrator și are verificare de sănătate (healthcheck). Documentele încărcate se păstrează în volumul `data`. Pentru răspunsuri formulate de AI, pune `ANTHROPIC_API_KEY` în mediu înainte de pornire; fără cheie, aplicația răspunde cu fragmentele găsite.

## Structura

```text
src/doc_chat/
  documents.py  citirea PDF/TXT/MD și împărțirea în fragmente, cu pagina
  search.py     BM25 și normalizarea textului românesc
  answer.py     răspunsul extractiv sau cu Claude, mereu cu surse
  store.py      biblioteca de documente (index pe disc, adăugare, ștergere)
  app.py        aplicația web și pagina de chat
  cli.py        linia de comandă
tests/          15 teste: căutare, răspunsuri, pagini PDF, AI simulat, API, CLI
```

## Teste

```bash
pytest -q
ruff check src tests
```

---

**English:** A small RAG app: documents are chunked with page metadata, indexed with a from-scratch BM25 tuned for
Romanian, and questions are answered extractively or by Claude using only the retrieved passages, always with
citations. FastAPI web UI, REST API and CLI. 15 tests, CI with GitHub Actions.

Autor: **Dicusară Marius** · Licență: [MIT](LICENSE)
