# Bioacustica Pro

Bioacustica Pro è un software sperimentale di bioacustica pensato per ricercatori ciechi e ipovedenti. Permette di esplorare registrazioni audio con menu testuali, descrizioni accessibili dello spettrogramma, sonificazione, annotazioni, confronti e strumenti di apprendimento automatico, usando la sintesi vocale invece della sola vista.

Versione preparata per la pubblicazione: 5.6.10 Cumulativa.

## Accessibilità

- Interfaccia a menu testuali, utilizzabile con VoiceOver su macOS e NVDA su Windows.
- Rapporti in testo semplice, CSV e JSON leggibili con screen reader.
- Descrizioni testuali di creste e spettrogrammi, sonificazione stereo.
- Nessuna informazione essenziale affidata solo al colore o a grafici senza alternativa testuale.

## Installazione

Serve Python 3.12. Dalla cartella del progetto:

```bash
python3 -m pip install -r requirements_ml.txt
python3 laboratorio_bioacustica_pro.py
```

Su Windows usa `py` invece di `python3`. Il file `requirements_lock_linux_5610.txt` vale solo per l'ambiente Linux x86_64 collaudato, non per Mac o Windows.

## Dati

Il repository non contiene dataset di terzi. Gli strumenti possono scaricare dati da fonti esterne, per esempio il dataset Watkins tramite Hugging Face, solo su richiesta dell'utente e secondo le condizioni delle rispettive fonti. Controlla sempre licenza e attribuzione prima di ridistribuire audio o annotazioni.

## Limiti scientifici

Bioacustica Pro è sperimentale. Similarità, rilevamenti e classificazioni sono candidati da verificare, non identificazioni certificate di specie o individui. Le metriche interne e sintetiche non equivalgono ad accuratezza su specie reali. Separa sempre gruppi di addestramento, calibrazione e test per individuo, sessione e registrazione, ed evita duplicati tra partizioni.

## Licenza

Bioacustica Pro è distribuito con licenza GNU General Public License versione 3. Vedi il file `LICENSE`.

## Citazione

Se usi Bioacustica Pro in una ricerca, cita il progetto, la versione usata e i dataset originali con le loro attribuzioni.
