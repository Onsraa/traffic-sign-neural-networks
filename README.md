# Mini-Projet : Détection et Classification de Panneaux de Signalisation

## 📋 Informations générales

| | |
|---|---|
| **Cours** | 6INF911 - Réseaux de Neurones |
| **Auteurs** | Arthur Jeanne, Jeanne Ladune, Teddy Truong |
| **Dataset** | GTSDB (German Traffic Sign Detection Benchmark) |
| **Date** | Décembre 2025 |

---

## 🎯 Objectifs du projet

1. **Classification de panneaux** : Comparer MLP, CNN et Transfer Learning sur le dataset GTSDB
2. **Localisation de formes** : Entraîner un U-Net à détecter les contours de formes géométriques

---

## 📁 Structure du projet
```
.
├── Mini_Projet_GTSDB.ipynb    # Notebook principal
├── README.md                   # Ce fichier
├── data/
│   └── GTSBD/
│       └── train/
│           ├── 00000.ppm ... 00599.ppm
│           └── gt.txt
└── weights/                    # Poids des modèles (à générer)
    ├── mlp_model.h5
    ├── cnn_model.h5
    ├── transfer_learning_model.h5
    └── unet_model.h5
```

---

## 🔧 Installation
```bash
# Cloner le projet
git clone <repository_url>
cd Mini_Projet_RN

# Créer un environnement virtuel
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# ou .venv\Scripts\activate  # Windows

# Installer les dépendances
pip install numpy pandas matplotlib opencv-python scikit-learn tensorflow keras seaborn
```

### ⚠️ Fix SSL pour macOS
Ajouter au début du notebook si erreur SSL :
```python
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
```

---

## 📊 Résultats

### Classification (GTSDB)

| Modèle | Test Accuracy | Test Loss |
|--------|---------------|-----------|
| MLP | 63.64% | 1.1075 |
| CNN | **96.97%** | 0.1265 |
| Transfer Learning (Phase 2) | 94.95% | - |

### Segmentation (U-Net)

| Scénario | IoU Moyen |
|----------|-----------|
| Mono-objet | 99.93% |
| Multi-objets | 97.56% |

---

## 🏗️ Architectures

### MLP
```
Input (3072) → Dense(512) → Dense(256) → Dense(128) → Softmax
```

### CNN
```
Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Conv2D(128) → Dense(128) → Softmax
```

### Transfer Learning
```
MobileNetV2 (gelé) → GlobalAvgPool → Dense(256) → Dense(128) → Softmax
```

### U-Net
```
Encoder (3 blocs) → Bottleneck → Decoder (3 blocs + skip connections) → Sigmoid
```

---

## 🚀 Utilisation

1. Télécharger le dataset GTSDB depuis [ce lien](https://erda.ku.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html)
2. Extraire les images `00000.ppm` à `00599.ppm` et `gt.txt` dans `data/GTSBD/train/`
3. Exécuter le notebook `Mini_Projet_GTSDB.ipynb` cellule par cellule

---

## 📈 Conclusions

- **MLP vs CNN** : Le CNN surpasse le MLP de +33% grâce à l'exploitation de la structure spatiale
- **CNN vs Transfer Learning** : Performances similaires, mais le TL converge 2x plus vite
- **U-Net** : Excellente généralisation mono → multi-objets (IoU > 97%)

---

## 📚 Références

- [GTSDB Dataset](https://benchmark.ini.rub.de/gtsdb_dataset.html)
- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [MobileNetV2](https://arxiv.org/abs/1801.04381)