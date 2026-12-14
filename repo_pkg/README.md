# Simulazione del capitolo 6 della tesi

Codice e risultati della simulazione descritta nel capitolo 6 della tesi di laurea magistrale di Dario Pinto, *Sicurezza dei sistemi di Intelligenza Artificiale e protezione dei dati personali: il raccordo tra art. 15 AI Act e art. 32 GDPR nella prospettiva tecnico-applicativa di un sistema predittivo sanitario* (relatore Prof. Giuseppe Vaciago).

La simulazione usa un modello sostituto (non l'Epic Sepsis Model, che è proprietario) addestrato sui due insiemi di addestramento della PhysioNet/Computing in Cardiology Challenge 2019 e serve a illustrare i criteri di verifica della Tabella 2.1 della tesi. Non è una validazione clinica.

## Dati

PhysioNet/Computing in Cardiology Challenge 2019, insiemi di addestramento A e B, DOI 10.13026/v64v-d857, licenza CC BY 4.0. I dati non sono inclusi in questa repository e vanno scaricati dalla pagina di PhysioNet. Un paziente per file `.psv`, osservazioni orarie.

## Struttura

- `code/load.py` legge e unisce i due insiemi
- `code/feat.py` costruisce le variabili e applica le perturbazioni
- `code/run1.py` partizione 60/20/20 per paziente e matrice delle variabili
- `code/run2.py` modelli, trasferimento, ricalibrazione, scostamento, classificatore di dominio, dati mancanti e ritardi (Tabelle 6.5-6.7)
- `code/run3.py` soglie sul 18% di pazienti allertati e differenze appaiate
- `code/run4.py` prova sulle variabili con disponibilità comparabile nei due siti
- `results/` uscite usate nella tesi (`results.json`, `results3.json`, `results4.json`) e registri di esecuzione di run3 e run4

## Come riprodurre

```
pip install -r requirements.txt
export THESIS_BASE=/percorso/di/lavoro      # contiene data/training_setA e data/training_setB
python code/load.py
python code/run1.py
python code/run2.py
python code/run3.py
python code/run4.py
```

Le uscite sono scritte in `$THESIS_BASE/work/out/`. Gli script girano in sequenza e su CPU. Con `load.py` e `run1.py` ho verificato che la matrice delle variabili prodotta con questi percorsi coincide con quella usata per i risultati della tesi. `run2.py` è la fase più lunga per i 1.000 ricampionamenti.

## Parametri e semi

| Elemento | Valore |
|---|---|
| Software | Python 3.13, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, scipy 1.18.1 |
| Partizione | Per paziente, stratificata per sito e per esito, 60% addestramento, 20% validazione, 20% test. Semi 42 (addestramento contro resto) e 43 (validazione contro test) |
| Variabili | 70 variabili. Ultimo valore noto di ciascuna variabile clinica, tempo dall'ultima misura e quattro variabili statiche. EtCO2 esclusa dal modello |
| Modello | `HistGradientBoostingClassifier`, 200 iterazioni, tasso di apprendimento 0,1, 31 foglie, minimo 200 campioni per foglia, regolarizzazione L2 pari a 1,0, `random_state=0`. Un modello per sito. Parametri fissati a priori e non ottimizzati |
| Soglie | Tabella di trasferimento: sensibilità dell'80% stimata sulla validazione del sito di origine e, con ricalibrazione, del sito di destinazione. Analisi delle allerte: 18% dei pazienti allertati, stimato sulla validazione |
| Ricalibrazione | Regressione logistica sul logit del punteggio, stimata sulla validazione del sito di destinazione e applicata al test |
| Perturbazioni | Solo sul test. Cancellazione del 25%, 50% e 75% dei valori di laboratorio con semi 1 e 2. Ritardo di 3 e 6 ore. Rimozione degli indicatori di tempo dall'ultima misura |
| Intervalli di confidenza | Bootstrap per paziente, 1.000 ricampionamenti, percentili 2,5 e 97,5. Semi 0 (metriche orarie), 1 (metriche per paziente), 3 (differenze appaiate), 7 (variabili comuni) |
| Classificatore di dominio | Stessa famiglia di modelli, 100 iterazioni, seme 5 per il campionamento (60.000 ore per sito in addestramento, 30.000 per sito in test) e `random_state=0` |

## Risultati di riferimento

AUROC oraria, modello addestrato e valutato sullo stesso sito, A 0,810 e B 0,851. Trasferimento, A verso B 0,728 e B verso A 0,737. I valori completi con gli intervalli sono in `results/`.

## English summary

Code and results for the simulation in Chapter 6 of the thesis above. A surrogate gradient-boosting model is trained on PhysioNet/CinC 2019 training sets A and B (not included, CC BY 4.0, DOI 10.13026/v64v-d857) to illustrate the verification criteria of Table 2.1. It is not a clinical validation. Set `THESIS_BASE`, place the data in `data/training_setA` and `data/training_setB`, and run `load.py`, `run1.py`, `run2.py`, `run3.py`, `run4.py` in order. Seeds and parameters are listed in the table above.

## Licenza

Codice con licenza MIT (file `LICENSE`). I dati restano soggetti alla licenza della PhysioNet.
