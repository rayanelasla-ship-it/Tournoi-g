# Révision orale — Projet CNN (Fashion-MNIST)

Objectif : répondre clairement à la prof lors de la validation (compréhension + exécution du code).

---

## 1. Pitch du projet (30 secondes)

> J’ai construit un CNN avec Keras Sequential pour classer des images Fashion-MNIST (vêtements, 10 classes).  
> J’ai préparé les données (normalisation + reshape), modifié l’architecture (filtres, couches, Dropout), ajusté le nombre d’époques, puis évalué la précision et tracé les courbes d’apprentissage.

---

## 2. Questions fréquentes + réponses modèles

### Données

**Q : C’est quoi Fashion-MNIST ?**  
Images 28×28 en niveaux de gris, 10 classes de vêtements (T-shirt, pantalon, pull, robe, manteau, sandale, chemise, sneaker, sac, bottine). Plus difficile que MNIST (chiffres).

**Q : Pourquoi normaliser entre 0 et 1 ?**  
Les pixels vont de 0 à 255. Diviser par 255 met les valeurs dans [0, 1], ce qui stabilise l’entraînement (gradients plus réguliers, convergence plus rapide).

**Q : Pourquoi le reshape / ajouter un canal ?**  
`Conv2D` attend `(hauteur, largeur, canaux)`. Fashion-MNIST est en niveaux de gris → 1 canal.  
Forme finale typique : `(n, 28, 28, 1)`.

**Q : Train / test, c’est quoi ?**  
- Train : apprendre les poids.  
- Test : mesurer la généralisation sur des images jamais vues.

---

### Architecture CNN

**Q : À quoi sert une couche Conv2D ?**  
Elle extrait des caractéristiques locales (bords, textures, motifs) via des filtres (kernels) qui glissent sur l’image.

**Q : Que signifie `filters=32`, `kernel_size=(3,3)` ?**  
- 32 filtres → 32 cartes de caractéristiques.  
- 3×3 → taille de chaque filtre.  
Chaque filtre apprend un motif différent.

**Q : Pourquoi `activation='relu'` ?**  
ReLU (`max(0, x)`) introduit de la non-linéarité, accélère l’apprentissage et limite le vanishing gradient.

**Q : À quoi sert MaxPooling2D ?**  
Réduit la taille spatiale (ex. 2×2 → divise hauteur/largeur par 2), garde l’info importante, diminue le coût de calcul et aide à la robustesse (légère invariance à la translation).

**Q : Pourquoi Flatten ?**  
Transforme les cartes 2D en un vecteur 1D pour alimenter les couches Dense (fully connected).

**Q : Pourquoi Dense + Softmax à la fin ?**  
- Dense : combine les caractéristiques pour décider de la classe.  
- Softmax : produit 10 probabilités (somme = 1). On prend la classe de proba max.

**Q : Pourquoi modifier l’architecture (obligatoire) ?**  
Pour montrer qu’on ne recopie pas un modèle tout fait : plus/moins de filtres, plus/moins de blocs Conv+Pool, taille des Dense, etc., puis comparer l’effet sur la précision / le surapprentissage.

---

### Régularisation & entraînement

**Q : C’est quoi le Dropout ? Pourquoi l’ajouter ?**  
Pendant l’entraînement, on “éteint” aléatoirement une fraction de neurones (ex. 0.25 ou 0.5). Ça évite que le réseau mémorise trop le train (surapprentissage) et améliore souvent le test.

**Q : C’est quoi le surapprentissage (overfitting) ?**  
Train accuracy haute, test accuracy plus basse (ou train loss ↓ pendant que val/test loss ↑). Le modèle mémorise au lieu de généraliser.

**Q : Comment tu le détectes sur tes courbes ?**  
Si la précision train continue de monter tandis que la précision test stagne/baisse, ou si la loss test remonte → overfitting. Dropout + moins d’époques (ou early stopping) aident.

**Q : Pourquoi Adam ?**  
Optimiseur adaptatif (learning rate par paramètre), souvent bon choix “par défaut” pour les CNN.

**Q : Quelle loss utilises-tu ?**  
- Labels en entiers (0..9) → `sparse_categorical_crossentropy`  
- Labels one-hot → `categorical_crossentropy`

**Q : Pourquoi ajuster le nombre d’époques (obligatoire) ?**  
Trop peu → sous-apprentissage. Trop → surapprentissage / temps perdu. On cherche un bon compromis via les courbes.

**Q : C’est quoi une époque (epoch) ?**  
Un passage complet sur tout le jeu d’entraînement.

**Q : C’est quoi le batch size ?**  
Nombre d’images traitées avant une mise à jour des poids. Plus petit = updates plus fréquents / bruit ; plus grand = plus stable mais plus de mémoire.

---

### Évaluation

**Q : Quelle métrique regardes-tu ?**  
Accuracy (précision) sur le test : % de bonnes classifications.

**Q : Que montrent les courbes matplotlib ?**  
- Accuracy train vs test (ou val) par époque  
- Loss train vs test (ou val) par époque  
Elles justifient le choix du nombre d’époques et montrent s’il y a overfitting.

**Q : Quel score est “bon” ?**  
Sur Fashion-MNIST, un CNN simple peut souvent atteindre ~90%+ selon l’architecture. L’important : expliquer tes choix et tes courbes, pas juste le chiffre.

---

## 3. Schéma mental du pipeline

```
Image 28×28×1
    → Conv2D (+ ReLU)     # extraction de motifs
    → MaxPooling2D        # réduction spatiale
    → (éventuellement d’autres blocs Conv+Pool)
    → Flatten             # vecteur
    → Dense (+ ReLU)
    → Dropout             # régularisation
    → Dense(10, softmax)  # 10 classes
```

---

## 4. Vocabulaire à maîtriser (checklist)

| Terme | En une phrase |
|--------|----------------|
| Convolution | Filtre qui détecte un motif local |
| Filtre / kernel | Petite matrice apprise (ex. 3×3) |
| Feature map | Sortie d’un filtre sur l’image |
| Pooling | Sous-échantillonnage (souvent max 2×2) |
| Fully connected (Dense) | Chaque neurone relié à tous les précédents |
| Softmax | Probabilités sur les classes |
| Dropout | Désactivation aléatoire de neurones à l’entraînement |
| Overfitting | Trop bon sur le train, moins bon sur le test |
| Underfitting | Trop simple / pas assez entraîné, mauvais partout |
| Epoch | Un passage sur tout le train |
| Batch | Petit groupe d’exemples pour une update |
| Adam | Optimiseur adaptatif |
| Cross-entropy | Loss de classification multi-classes |

---

## 5. Démo code : ce que la prof peut te demander de montrer

1. Chargement + shapes des données  
2. Normalisation `/ 255` et reshape `(..., 28, 28, 1)`  
3. `model.summary()` : expliquer chaque couche  
4. `compile(...)` : loss, optimizer, metrics  
5. `fit(...)` : epochs (et pourquoi ce nombre)  
6. `evaluate(...)` sur le test  
7. Graphiques accuracy/loss

### Mini-structure de code (repère)

```python
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),  # obligatoire conceptuellement
    layers.Dense(10, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history = model.fit(
    x_train, y_train,
    epochs=12,              # à ajuster selon tes courbes
    batch_size=64,
    validation_split=0.1,   # utile pour voir l’overfitting
)

test_loss, test_acc = model.evaluate(x_test, y_test)
print("Test accuracy:", test_acc)

plt.plot(history.history["accuracy"], label="train")
plt.plot(history.history["val_accuracy"], label="val")
plt.legend(); plt.title("Accuracy"); plt.show()

plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="val")
plt.legend(); plt.title("Loss"); plt.show()
```

> Adapte les nombres (filtres, dropout, epochs) à **ton** notebook : la prof vérifie que tu expliques **tes** choix.

---

## 6. Phrases “si tu bloques”

- **Sur une couche :** “Elle transforme l’entrée de forme A en forme B pour faire [extraction / réduction / classification].”  
- **Sur un hyperparamètre :** “J’ai testé X puis Y ; Y donnait une meilleure précision test / moins d’overfitting.”  
- **Sur un mauvais score :** “Les courbes montrent [under/overfitting] ; j’augmenterais [données d’aug / dropout / epochs / profondeur] selon le cas.”

---

## 7. Auto-test rapide (réponds à voix haute)

1. Pourquoi `/255` et reshape en `(28,28,1)` ?  
2. Différence Conv2D vs Dense ?  
3. Rôle de MaxPooling ?  
4. Pourquoi Softmax et pas ReLU en sortie ?  
5. À quoi sert Dropout ?  
6. Comment tu choisis le nombre d’époques ?  
7. Comment tu lis tes courbes pour détecter l’overfitting ?  
8. Quelle loss et pourquoi (sparse vs categorical) ?

Si tu réponds fluide aux 8 → tu es prêt pour la séance.
