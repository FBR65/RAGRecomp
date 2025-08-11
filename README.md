# RAG RECOMP

RECOMP (Retrieve, Compress, Prepend) - Retrieval-Augmented Language Models with Compression and Selective Augmentation

Based on the paper: [RECOMP: IMPROVING RETRIEVAL-AUGMENTED LMS WITH COMPRESSION AND SELECTIVE AUGMENTATION](https://arxiv.org/abs/2310.04408) published on arXiv:2310.04408

## Überblick

RAG RECOMP implementiert die RECOMP-Methode, die Dokumente abruft, komprimiert und sie dann einem Sprachmodell (LM) voranstellt. Dies reduziert die Rechenkosten und hilft dem LM, sich auf relevante Informationen zu konzentrieren.

## Wichtige Funktionen

- **Extraktive Kompression**: Wählt relevante Sätze aus abgerufenen Dokumenten mit Embeddings aus
- **Abstraktive Kompression**: Erzeugt abfragefokussierte Zusammenfassungen mit Sprachmodellen
- **Selektive Erweiterung**: Gibt leere Zusammenfassungen zurück, wenn Dokumente irrelevant sind
- **Effizienz**: Erreicht Kompressionsraten von nur 6% mit minimalem Leistungsverlust
- **Übertragbarkeit**: Kompressoren können zwischen verschiedenen Sprachmodellen übertragen werden
- **Ollama-Integration**: Vollständige Unterstützung für Ollama mit OpenAI-kompatibler API

## Architektur

```
Benutzeranfrage → Abruf → Dokumentenkompression → LM-Eingabe → Antwort
```

## Installation

### Voraussetzungen

- Python 3.10+
- Ollama installiert und läuft
- Benötigte Python-Pakete (siehe pyproject.toml)

### Einrichtung

```bash
# Repository klonen
git clone <repository-url>
cd RAGRecomp

# Virtuelle Umgebung erstellen
python -m venv .venv
.venv\Scripts\activate

# Abhängigkeiten installieren
pip install -e .
```

### Modell-Download

```bash
# Benötigte Modelle herunterladen
ollama pull bge-m3:latest
ollama pull qwen3:latest
```

## Schnellstart

```python
from ragrecomp import RECOMP

# RECOMP-Pipeline initialisieren
recomp = RECOMP(compressor_type="extractive")

# Dokumente hinzufügen
documents = [
    {
        "id": "doc1",
        "text": """Der Nobelpreis für Physik ist eine jährliche Auszeichnung der Königlich-Schwedischen Akademie der Wissenschaften für die herausragendsten Beiträge zur Menschheit im Bereich Physik. Er ist einer der fünf Nobelpreise, die durch das Testament von Alfred Nobel im Jahr 1895 ins Leben gerufen und seit 1901 verliehen werden. Der erste Nobelpreis für Physik wurde an Wilhelm Röntgen für seine Entdeckung der Röntgenstrahlen verliehen."""
    },
    {
        "id": "doc2",
        "text": """Marie Curie war eine polnisch-stämmige, naturalisierte französische Physikerin und Chemikerin, die bahnbrechende Forschung auf dem Gebiet der Radioaktivität betrieb. Sie war die erste Frau, die einen Nobelpreis gewann, die erste Person und einzige Frau, die den Nobelpreis zweimal gewann, und die einzige Person, die den Nobelpreis in zwei wissenschaftlichen Fachgebieten gewann. Sie gewann 1903 den Nobelpreis für Physik und 1911 den Nobelpreis für Chemie."""
    }
]
recomp.add_documents(documents)

# Anfrage verarbeiten
query = "Wer hat den ersten Nobelpreis für Physik bekommen?"
response = recomp.process(query)
print(response)
```

## CLI-Benutzung

### Setup

```bash
# Setup durchführen
ragrecomp setup --download-models

# Umgebungsvorlage erstellen
ragrecomp setup --env-template
```

### Abfragen

```bash
# Mit Beispieldokumenten abfragen
ragrecomp query --sample "Wer hat den ersten Nobelpreis für Physik bekommen?"

# Mit benutzerdefinierten Dokumenten abfragen
ragrecomp query --document meine_dokumente.json "Was ist Quantenmechanik?"

# Detaillierte Ausgabe
ragrecomp query --sample "Wer hat den ersten Nobelpreis für Physik bekommen?" --verbose

# Kompression bewerten
ragrecomp query --sample "Wer hat den ersten Nobelpreis für Physik bekommen?" --evaluate

# Abstraktiven Kompressor verwenden
ragrecomp query --sample "Wer hat den ersten Nobelpreis für Physik bekommen?" --set compressor_type=abstractive
```

### Konfiguration

```bash
# Aktuelle Konfiguration anzeigen
ragrecomp config --show

# Konfiguration setzen
ragrecomp config --set compressor_type=abstractive llm_temperature=0.5

# Konfiguration zurücksetzen
ragrecomp config --reset

# Konfiguration validieren
ragrecomp config --validate
```

## Konfiguration

Das System verwendet die folgenden Modelle:
- **Embedder**: bge-m3:latest (über Ollama mit direkter API)
- **Sprachmodell**: Qwen3:latest (über Ollama mit OpenAI-kompatibler API)
- **Abruf**: BM25 oder Contriever

### Konfigurationsdatei

Die Konfiguration wird über eine JSON-Datei und Umgebungsvariablen verwaltet. Die Standardkonfigurationsdatei befindet sich in `~/.ragrecomp/config.json`.

```json
{
  "embedder": {
    "model_name": "bge-m3:latest",
    "ollama_url": "http://localhost:11434"
  },
  "llm": {
    "model_name": "qwen3:latest", 
    "ollama_url": "http://localhost:11434",
    "temperature": 0.7
  },
  "pipeline": {
    "compressor_type": "extractive",
    "compress": true
  }
}
```

### Umgebungsvariablen

```bash
# Modelle
export EMBEDDER_MODEL=bge-m3:latest
export LLM_MODEL=qwen3:latest

# URLs
export OLLAMA_URL=http://localhost:11434

# Pipeline
export COMPRESSOR_TYPE=extractive
export COMPRESS=true
```

## Projektstruktur

```
ragrecomp/
├── models/          # Embedding- und Sprachmodelle
│   ├── embedder.py  # Embedding-Modell mit Ollama-Unterstützung
│   ├── llm.py       # Sprachmodell mit Ollama-Unterstützung
│   └── ollama_client.py  # Ollama-Client mit direkter und OpenAI-kompatibler API
├── retrieval/       # Dokumentenabruf-Komponenten
├── compression/     # Extraktive und abstraktive Kompression
├── config/         # Konfigurationsverwaltung
├── cli.py          # Kommandozeilenschnittstelle
└── recomp_pipeline.py  # Hauptpipeline
```

## Fortgeschrittene Verwendung

### Benutzerdefinierte Dokumente

```python
import json

# Dokumente aus JSON-Datei laden
with open('documents.json', 'r', encoding='utf-8') as f:
    documents = json.load(f)

recomp.add_documents(documents)
```

### Detaillierte Analyse

```python
# Detaillierte Pipeline-Informationen erhalten
result = recomp.process(
    query="Wer hat den Nobelpreis bekommen?",
    return_pipeline_info=True,
    evaluate=True
)

print(f"Antwort: {result['response']}")
print(f"Verarbeitungszeit: {result['pipeline_info']['total_time']:.2f}s")
print(f"Kompressionsqualität: {result['compression_evaluation']['quality_score']:.2f}")
```

### Pipeline speichern/laden

```python
# Pipeline speichern
recomp.save_pipeline("meine_pipeline")

# Pipeline laden
recomp.load_pipeline("meine_pipeline")
```

## Kompressor-Typen

### Extraktiver Kompressor

Wählt die relevantesten Sätze aus den abgerufenen Dokumenten basierend auf:
- Kosinus-Ähnlichkeit zwischen Abfrage und Satz-Embeddings
- Optional: LLM-gestützte Bewertung der Relevanz

```python
from ragrecomp import RECOMP

# Extraktiven Kompressor verwenden
recomp = RECOMP(
    compressor_type="extractive",
    top_n=3,
    similarity_threshold=0.3
)
```

### Abstraktiver Kompressor

Erzeugt eine zusammenfassende Synthese aus mehreren Dokumenten:
- Verwendet das LLM zur Generierung einer prägnanten Zusammenfassung
- Fokussiert sich auf die Beantwortung der Benutzeranfrage
- Kann leere Ergebnisse zurückgeben, wenn Dokumente irrelevant sind

```python
from ragrecomp import RECOMP

# Abstraktiven Kompressor verwenden
recomp = RECOMP(
    compressor_type="abstractive",
    max_summary_length=200,
    temperature=0.3
)
```

## Beispiele

### Beispiel 1: Extraktive Kompression

```python
from ragrecomp import RECOMP

# Pipeline initialisieren
recomp = RECOMP(compressor_type="extractive")

# Dokumente hinzufügen
documents = [
    {
        "id": "doc1",
        "text": """Künstliche Intelligenz (KI) ist ein Bereich der Informatik, der sich mit der Entwicklung von Systemen beschäftigt, die Aufgaben ausführen, die normalerweise menschliche Intelligenz erfordern. Dazu gehören maschinelles Lernen, natürliche Sprachverarbeitung, Computersehen und Robotik. Moderne KI-Systeme verwenden Algorithmen und maschinelles Lernen, um aus Daten zu lernen und Vorhersagen zu treffen."""
    }
]
recomp.add_documents(documents)

# Anfrage verarbeiten
response = recomp.process("Was ist künstliche Intelligenz?")
print(response)
```

### Beispiel 2: Abstraktive Kompression

```python
from ragrecomp import RECOMP

# Abstraktiven Kompressor verwenden
recomp = RECOMP(compressor_type="abstractive", max_summary_length=100)

# Mehrere Dokumente hinzufügen
documents = [
    {
        "id": "doc1",
        "text": """Klimawandel bezieht sich auf langfristige Veränderungen der Temperaturen und Wettermuster. Seit dem 19. Jahrhundert hat die Aktivität des Menschen die Erwärmung des Planeten durch die Verbrennung fossiler Brennstoffe verursacht, die eine Treibhausgas-Emission erzeugen, die die Erdatmosphäre einkapselt."""
    },
    {
        "id": "doc2", 
        "text": """Die Erwärmung der Erde führt zu mehr extremen Wetterereignissen, einschließlich Hitzewellen, Dürren, Starkregen und steigenden Meeresspiegeln. Diese Veränderungen beeinträchtigen Ökosysteme, Landwirtschaft und menschliche Gemeinschaften weltweit."""
    }
]
recomp.add_documents(documents)

# Anfrage verarbeiten
response = recomp.process("Was sind die Auswirkungen des Klimawandels?")
print(response)
```

## Fehlerbehebung

### Häufige Probleme

1. **Ollama nicht erreichbar**
   ```bash
   # Überprüfen, ob Ollama läuft
   ollama list
   
   # Ollama starten (falls nötig)
   ollama serve
   ```

2. **Modelle nicht gefunden**
   ```bash
   # Modelle herunterladen
   ollama pull bge-m3:latest
   ollama pull qwen3:latest
   ```

3. **Speicherprobleme**
   - Reduzieren Sie die `chunk_size` im Retriever
   - Verwenden Sie kleinere Modelle
   - Erhöhen Sie den `similarity_threshold` im Kompressor

### Debug-Modus

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Jetzt werden detaillierte Logs angezeigt
response = recomp.process("Was ist KI?")
```

## Tests

```bash
# Grundlegende Tests durchführen
python main.py
```

## Lizenz

Dieses Projekt folgt der gleichen Lizenz wie das ursprüngliche RECOMP-Paper.

## Beiträge

Beiträge willkommen! Bitte erstellen Sie ein Issue oder einen Pull Request.

## Referenzen

- Xu, F., Shi, W., & Choi, E. (2023). RECOMP: IMPROVING RETRIEVAL-AUGMENTED LMS WITH COMPRESSION AND SELECTIVE AUGMENTATION. arXiv:2310.04408.
