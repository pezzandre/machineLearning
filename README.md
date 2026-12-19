# Classificazione del tipo di targa russa

Progetto di Machine Learning — SUPSI, dicembre 2026
**Autori:** Andrea Pezzolla · Matteo Maruca

Una pipeline di machine learning end-to-end che, partendo da un dataset di *object detection*, ritaglia ogni targa e ne predice il tipo tra 5 classi.

## Dataset

- **Fonte:** [Kaggle – Russian License Plates, 5 class detection](https://www.kaggle.com/datasets/dimahkiin/russian-license-plates-5-class-detection)
- **Contenuto:** 2947 foto di veicoli con annotazioni YOLO (una riga per targa con classe e bounding box), per un totale di 3173 targhe annotate
- **Target:** `class_id`, 5 classi
- **Feature:** i pixel RGB del ritaglio ridimensionato

| id | classe     | aspetto                          |
|----|------------|----------------------------------|
| 0  | civilian   | sfondo bianco, caratteri neri    |
| 1  | taxi       | sfondo giallo                    |
| 2  | military   | sfondo nero, caratteri bianchi   |
| 3  | police     | sfondo blu                       |
| 4  | diplomatic | sfondo rosso                     |

Lo split è già fornito dal dataset:

| split | targhe | uso |
|-------|--------|-----|
| Train | 2472 | tuning (cross-validation) e addestramento |
| Val   | 328  | confronto tra modelli e scelta del migliore |
| Test  | 311  | valutazione finale, una sola volta |

Le classi sono sbilanciate (i taxi sono solo il 5% del train): per questo si usano i pesi delle classi in addestramento e l'**F1 macro** come metrica principale.

## Pipeline

1. **Caricamento** — annotazioni YOLO in un DataFrame (3173 righe)
2. **Pulizia** — rimosse 35 foto senza targa e 27 targhe < 30×10 px o con proporzioni anomale
3. **Ritaglio** — bounding box → pixel, resize a 64×14 RGB (la targa reale è 520×112 mm ≈ 4.6:1)
4. **Vettore** — ritaglio appiattito: 64·14·3 = 2688 feature
5. **Preprocessing** — pixel /255, `StandardScaler` stimato sul train, pesi delle classi
6. **Modelli** — rete Keras, KNN, Random Forest, ensemble

### Scelte per una valutazione corretta

- **Niente leakage:** `StandardScaler` e `PCA` stanno dentro una `Pipeline` di scikit-learn, quindi in cross-validation vengono stimati solo sui fold di training.
- **Gruppi per foto:** alcune foto contengono più targhe; con `StratifiedGroupKFold(5)` (groups = immagine) le targhe della stessa foto finiscono sempre nello stesso fold.
- **Classi sbilanciate:** con `class_weight="balanced"` un taxi pesa 4.05 e un civilian 0.46; i modelli si scelgono sull'F1 macro, non sull'accuracy.

Una proiezione **UMAP** esplorativa mostra che taxi e diplomatic formano gruppi compatti e separati, mentre civilian, military e police si sovrappongono: ci si aspetta che gli errori siano soprattutto tra queste tre classi.

## Modelli

| Modello | Tuning | Configurazione migliore |
|---------|--------|-------------------------|
| **Rete neurale Keras** (Dense ReLU → 5 logit, Adam, SparseCategoricalCrossentropy) | griglia a mano, 24 configurazioni + EarlyStopping sulla loss di val | 256-128-64, lr 1e-4, dropout 0.3, L2 1e-3 |
| **KNN** (StandardScaler → PCA → KNN) | GridSearchCV, 30 configurazioni × 5 fold | PCA 50, K = 5, weights = distance · F1 CV 0.893 |
| **Random Forest** (class_weight balanced, nessuno scaling) | GridSearchCV, 8 configurazioni × 5 fold | 400 alberi, max_depth None · F1 CV 0.945 |

**Ensemble:** `VotingClassifier` soft (KNN + Random Forest) e media delle softmax di 5 reti Keras con seed diversi.

## Risultati

**Validation set:** vince la rete Keras (F1 macro 0.980, accuracy 0.979).
- Il Voting fa peggio della sola Random Forest: dare lo stesso peso al KNN, molto più debole, la penalizza.
- L'ensemble di reti (0.971) è sotto la singola rete scelta (0.980), il cui punteggio è un po' ottimistico essendo la migliore di 24 (le singole reti stanno tra 0.967 e 0.983).

**Test set** (modello fissato prima di guardare il test, valutato una sola volta): **3 errori su 311 targhe**

| Metrica | Valore |
|---------|--------|
| Accuracy | 99.0% |
| F1 macro | 0.993 |
| AUC media one-vs-rest | 1.000 |
| Taxi riconosciuti | 16 / 16 |

### Analisi degli errori

- **military → civilian (2):** ritagli scuri e con poco contrasto; a 64×14 px lo sfondo nero non si distingue più.
- **civilian → military (1):** ritaglio tagliato male, con bande scure sopra e sotto che la fanno sembrare militare.

### Feature importance

- I pixel importanti sono nella fascia centrale (zona dei caratteri); i bordi del ritaglio contano poco.
- I canali R e B pesano di più (0.39 e 0.40): distinguono le targhe rosse e blu.
- Il canale G al centro separa il giallo dei taxi dal bianco dei civilian.

## Conclusioni

- **La rete regolarizzata è la migliore:** dropout, L2 ed early stopping portano a F1 macro 0.993 sul test.
- **I pesi delle classi sono efficaci:** tutti i 16 taxi del test riconosciuti.
- **KNN e Voting più deboli:** le distanze sui pixel sono sensibili alla luce, e il KNN peggiora la RF nel voting.
- **Stime incerte:** il test è piccolo e tra le reti migliori le differenze sono pari alla variabilità del seed.

## Struttura del repository

```
.
├── Progetto.ipynb                  # notebook con tutta la pipeline
├── Progetto.pdf                    # consegna del progetto
├── Presentazione_Progetto_ML.pptx  # slide della presentazione
└── dataset/                        # da scaricare da Kaggle (escluso da git)
    ├── data_multiclass.yaml
    ├── images/{train,val,test}
    └── labels/{train,val,test}
```

## Come eseguire

1. Scaricare il dataset da Kaggle e posizionarlo nella cartella `dataset/` con la struttura indicata sopra.
2. Installare le dipendenze:
   ```bash
   pip install numpy pandas matplotlib pillow pyyaml scikit-learn tensorflow keras umap-learn
   ```
3. Aprire ed eseguire `Progetto.ipynb`.
