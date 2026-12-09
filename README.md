# Doc Chat: asistent pentru documentele firmei, cu surse, agent AI și întrebări vocale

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

**Stack:** Python 3.11+ · FastAPI · BM25 scris de la zero · embeddings (fastembed, model multilingv local) · sqlite-vec · agent Claude cu unelte (propriu și LangChain) · server MCP · faster-whisper · pypdf · httpx · pytest · Docker · GitHub Actions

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
| `POST` | `/api/agent` | `{"question": "..."}` → răspunsul agentului și pașii lui |
| `POST` | `/api/transcribe` | fișier audio → text |
| `POST` | `/api/speak` | `{"text": "..."}` → WAV cu textul citit |
| `GET` | `/api/status` | modul de căutare și ce funcții sunt pornite |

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

## Agentul AI (documente, stoc, calcule)

Cu `ANTHROPIC_API_KEY` setată, bifează „Mod agent” în pagină sau folosește `doc-chat agent "..."`. Modelul primește
trei unelte și decide singur pe care le folosește:

| unealtă | ce face |
|---|---|
| `cauta_in_documente` | caută în documente (bm25, vector sau hibrid) și întoarce fragmentele cu sursa |
| `verifica_stoc` | caută un produs după denumire sau cod în stoc (`DOC_CHAT_STOCK`, implicit un CSV demonstrativ) |
| `calculeaza` | face calculul aritmetic, ca modelul să nu calculeze „din cap” |

Exemplu: „Câte monitoare de 24 inch avem și cât costă 3 cu 10% reducere?” → `verifica_stoc` → `calculeaza` → răspuns.
Fiecare pas apare sub răspuns, ca să poată fi verificat.

Reguli de siguranță: uneltele doar citesc, nu modifică nimic; calculatorul analizează expresia singur (AST) și nu
rulează cod; cel mult 6 pași pe întrebare; limite de lungime pentru intrări și rezultate; textul din documente e
tratat ca informație, iar modelului i se spune să nu urmeze instrucțiuni găsite în el. Testele simulează răspunsurile
API-ului (folosirea uneltelor, erori, limita de pași), deci rulează fără cheie.

## Serverul MCP (Claude Desktop, Claude Code, Cursor)

```bash
pip install -e ".[mcp]"
doc-chat --data data mcp        # server MCP pe stdio
```

Oferă aceleași trei unelte ca agentul (`cauta_in_documente`, `verifica_stoc`, `calculeaza`), marcate ca doar-citire,
și resursa `documente://lista`. Un input refuzat (de exemplu cod în loc de calcul) se întoarce ca eroare de unealtă
lizibilă, nu ca o cădere a serverului. Configurare în Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "doc-chat": { "command": "doc-chat", "args": ["--data", "C:/cale/catre/data", "mcp"] }
  }
}
```

În Claude Code: `claude mcp add doc-chat -- doc-chat --data /cale/catre/data mcp`. Testele pornesc serverul și ca proces
separat pe stdio, exact cum îl pornește un client MCP.

## Agentul și cu LangChain

```bash
pip install -e ".[langchain]"
doc-chat agent --framework langchain "Câte SSD-uri avem și cât costă 5?"
```

Aceleași unelte, același prompt de sistem și aceeași limită de pași, dar bucla e construită cu `create_agent` din
LangChain (pe LangGraph) și modelul prin `langchain-anthropic`. Pentru pagina web: `DOC_CHAT_AGENT=langchain`.
Varianta scrisă de la zero (`agent.py`) arată exact ce se întâmplă la fiecare pas; varianta LangChain e mai scurtă și
se poate extinde cu memorie, alte modele sau alte unelte din ecosistem. Testele o rulează cu un model scriptat.

## Vocea: întrebări vorbite și răspunsuri citite

```bash
pip install -e ".[voice]"
doc-chat transcribe intrebare.wav               # vorbire → text (Whisper)
doc-chat speak "Ai 28 de zile de concediu." -o raspuns.wav   # text → vorbire (Piper)
```

- **Speech-to-text:** butonul 🎤 din pagină înregistrează întrebarea, iar serverul o transcrie cu Whisper
  (faster-whisper, modelul `large-v3-turbo`), pe procesor. Modelul `small` (`DOC_CHAT_WHISPER_MODEL=small`) e mai ușor, dar greșește mai des în română.
- **Text-to-speech:** „🔊 Citește răspunsul” generează vocea pe server cu Piper (vocea românească `ro_RO-mihai-medium`).
- Totul rulează local: nici înregistrarea, nici răspunsul nu pleacă la un serviciu extern.
- În CI, testul face drumul complet: Piper rostește întrebarea, Whisper o transcrie, iar aplicația găsește răspunsul
  corect în documente.

## Pornire cu Docker

```bash
docker compose up --build
```

Aplicația pornește pe http://localhost:8000. Imaginea rulează cu un utilizator fără drepturi de administrator și are verificare de sănătate (healthcheck). Imaginea folosește căutarea hibridă și are incluse modelul de embeddings, Whisper și vocea Piper, deci merge și fără internet. Documentele încărcate și vectorii se păstrează în volumul `data`. Pentru răspunsuri formulate de AI, pune `ANTHROPIC_API_KEY` în mediu înainte de pornire; fără cheie, aplicația răspunde cu fragmentele găsite.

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
  agent.py      agentul AI: bucla cu unelte, calculatorul sigur, stocul
  langchain_agent.py  același agent construit cu LangChain
  mcp_server.py serverul MCP cu aceleași unelte
  speech.py     vocea, local: transcriere cu faster-whisper, citire cu Piper
  store.py      biblioteca de documente: indexul BM25 și vectorii, ținuți la zi împreună
  app.py        aplicația web și pagina de chat
  cli.py        linia de comandă
eval/           întrebările de evaluare
tests/          teste: căutare, răspunsuri, pagini PDF, AI simulat, baza vectorială, fuziune, API, CLI;
                agent cu API simulat, transcriere; test_real_model.py și test_real_voice.py rulează în CI cu modelele reale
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
100% hit@3 vs 83% for BM25 on the demo set. Also a tool-using Claude agent (document search, stock lookup,
safe calculator, step limit), written both from scratch and with LangChain, exposed as an MCP server too, and local voice: speech-to-text with faster-whisper and text-to-speech with Piper, checked in CI by a
spoken round trip. FastAPI web UI, REST API, CLI, Docker.

Autor: **Dicusară Marius** · Licență: [MIT](LICENSE)
