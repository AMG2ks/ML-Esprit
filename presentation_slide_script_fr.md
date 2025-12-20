# Script de Présentation : Problèmes Techniques - ML pour les Entreprises
## L'Histoire de la Construction d'un Système de Détection d'IA

---

## CONTENU DE LA DIAPOSITIVE (Mettez à jour ces éléments dans votre modèle Google Slides) :

**Point 01:**
- Titre: "Très Grand Jeu de Données"
- Sous-titre: "Plantages mémoire sur 800k échantillons"

**Point 02:**
- Titre: "Innovation"
- Sous-titre: "Entraînement par lots & HashingVectorizer"

**Point 03:**
- Titre: "Jeu de données insuffisant"
- Sous-titre: "Exemples ESL et textes courts manquants"

**Point 04:**
- Titre: "Réduction des coûts"
- Sous-titre: "Traitement CPU uniquement sur matériel standard"

**Point 05:**
- Titre: "Les prompts doivent être conservés"
- Sous-titre: "Prévenir la fuite de données avec division basée sur les prompts"

**Point 06:**
- Titre: "Relations clients"
- Sous-titre: "Les tests en conditions réelles ont révélé des lacunes critiques"

---

## L'HISTOIRE - Script de Présentation :

### Introduction (Mise en Scène)
"Laissez-moi vous raconter l'histoire de la construction de notre système de détection de texte généré par IA. Tout a commencé avec un objectif simple : distinguer le texte écrit par l'homme du contenu généré par IA. Mais ce qui semblait simple est rapidement devenu un parcours rempli de défis techniques, chacun nous enseignant des leçons précieuses sur le ML dans le monde réel."

---

### Chapitre 1 : Le Plantage - "Très Grand Jeu de Données"

**Le Début :**
"Nous avons commencé avec enthousiasme. Nous avions 800 000 échantillons de texte - un trésor de données. Nous les avons chargés dans notre système, avons appuyé sur exécuter, et... plantage. Nos machines ne pouvaient littéralement pas le gérer. Erreurs mémoire, plantages du noyau, tout échouait."

**La Lutte :**
"Chaque fois que nous essayions de traiter le jeu de données complet, notre système gelait ou plantait. Nous étions bloqués. Nous ne pouvions même pas dépasser la phase de chargement des données. C'était comme essayer de faire entrer un océan dans une piscine."

**La Découverte :**
"C'est alors que nous avons réalisé : les grands jeux de données ne concernent pas seulement d'avoir assez de données - ils concernent d'avoir la bonne approche. Nous sommes passés de matrices denses à des matrices creuses, avons implémenté un traitement par lots avec des lots de 10 000 échantillons, et soudainement... ça a fonctionné. Nous avons réduit l'utilisation mémoire de 95% et pouvions enfin traiter les 800 000 échantillons sans un seul plantage."

**La Leçon :**
"Cela nous a enseigné notre première leçon : quand vos machines souffrent, ne blâmez pas le matériel - innovez votre approche."

---

### Chapitre 2 : L'Innovation - "Entraînement par lots & HashingVectorizer"

**Le Défi :**
"Avec le problème mémoire résolu, nous avons fait face à un nouveau défi : la vectorisation TF-IDF traditionnelle nécessitait de stocker un vocabulaire massif en mémoire. Pour 800k échantillons, cela signifiait des gigaoctets de données de vocabulaire que nous n'avions tout simplement pas."

**La Percée :**
"Nous avons découvert HashingVectorizer - une technique qui ne stocke pas du tout le vocabulaire. Au lieu de cela, elle utilise des fonctions de hachage pour mapper directement les mots aux caractéristiques. Combiné avec l'entraînement par lots, nous pouvions traiter l'ensemble du jeu de données morceau par morceau, comme manger un éléphant une bouchée à la fois."

**Le Résultat :**
"Il ne s'agissait pas d'utiliser l'algorithme le plus sophistiqué - il s'agissait de trouver le bon outil pour le travail. Notre innovation était dans l'approche, pas la complexité. Nous avons construit un système qui pouvait s'entraîner sur des jeux de données massifs en utilisant du matériel standard."

**La Leçon :**
"La vraie innovation ne concerne pas la complexité - il s'agit de résoudre de vrais problèmes avec des solutions pratiques."

---

### Chapitre 3 : Le Réveil - "Exemples ESL et textes courts manquants"

**La Confiance :**
"Après avoir résolu les défis techniques, nous étions confiants. Notre modèle a atteint 91% de score F1 sur les données de validation. Nous pensions que c'était terminé. Nous pensions avoir construit quelque chose de génial."

**Le Réveil :**
"Ensuite, nous l'avons testé sur de vrais exemples. 'Tout est clair' - classé comme IA. 'Merci' - classé comme IA. 'J'ai besoin d'aide' - classé comme IA. Notre modèle parfait de 91% échouait sur les textes humains les plus simples. Nous n'avons atteint que 57% de précision sur notre suite de tests."

**La Prise de Conscience :**
"Nous avons réalisé que notre jeu de données avait un angle mort. Nous avions beaucoup de texte humain formel et bien écrit, mais il nous manquait la réalité désordonnée de la communication humaine - fautes de frappe, erreurs ESL, messages courts et décontractés. Notre modèle avait appris à reconnaître l'anglais parfait, mais pas l'écriture humaine réelle."

**La Solution :**
"Nous sommes donc retournés à la planche à dessin. Nous avons créé 195 nouveaux exemples d'entraînement - textes courts, erreurs ESL, messages décontractés. Nous avons enseigné à notre modèle à quoi ressemble la vraie communication humaine, pas seulement des exemples de manuel."

**La Leçon :**
"Quand le ML a des limites, c'est généralement parce que vos données ont des limites. Améliorez vos données, et votre modèle suivra."

---

### Chapitre 4 : La Réalité du Budget - "Traitement CPU uniquement sur matériel standard"

**Le Rêve :**
"Initialement, nous rêvions d'accélération GPU - entraînement rapide, performances de pointe. Nous l'avons essayé. Nous avons échoué. La mémoire GPU était insuffisante, et les instances GPU cloud étaient chères."

**Le Pivot :**
"Nous avons donc pivoté. Nous avons complètement abandonné l'accélération GPU et nous sommes concentrés sur le traitement CPU efficace. Nous avons optimisé chaque étape, utilisé des matrices creuses, implémenté un batching intelligent. Et vous savez quoi ? Ça a fonctionné parfaitement sur nos propres machines."

**La Surprise :**
"Nous n'avions pas besoin de services cloud coûteux. Nous n'avions pas besoin de GPU haut de gamme. Nous avions juste besoin d'ingénierie intelligente. Notre approche CPU uniquement fonctionnait sans problème sur du matériel standard, rendant le ML accessible sans casser la banque."

**La Leçon :**
"La réduction des coûts ne consiste pas à couper les coins ronds - il s'agit de trouver des solutions efficaces qui fonctionnent dans vos contraintes."

---

### Chapitre 5 : Le Danger Caché - "Prévenir la fuite de données avec division basée sur les prompts"

**La Découverte :**
"À mi-parcours du projet, nous avons découvert quelque chose d'alarmant. Notre jeu de données avait des prompts - des instructions données aux modèles IA. Et ces mêmes prompts apparaissaient dans les ensembles d'entraînement, de validation et de test. C'était un désastre qui attendait de se produire."

**Le Problème :**
"Si le modèle voyait les mêmes prompts pendant l'entraînement et les tests, il mémoriserait les modèles de prompts plutôt que d'apprendre à détecter le texte IA. Notre précision de 91% serait fausse - gonflée par la fuite de données."

**La Solution :**
"Nous avons implémenté une division basée sur les prompts. Nous nous sommes assurés que si un prompt apparaissait dans l'entraînement, il n'apparaîtrait jamais dans la validation ou les tests. Zéro chevauchement. Cela signifiait que notre modèle devait vraiment généraliser, pas seulement mémoriser."

**Le Résultat :**
"Notre score F1 de 91% est devenu significatif - il représentait une vraie généralisation, pas du surapprentissage. Nous pouvions faire confiance à notre modèle car nous savions qu'il n'avait pas triché."

**La Leçon :**
"Les prompts doivent être conservés séparément - pas seulement pour l'organisation, mais pour l'intégrité. Une division appropriée des données prévient le surapprentissage et assure des résultats fiables."

---

### Chapitre 6 : Le Test Client - "Les tests en conditions réelles ont révélé des lacunes critiques"

**Le Moment de Vérité :**
"Après tout notre travail technique, nous pensions être prêts. Nous avions résolu les problèmes mémoire, optimisé le traitement, augmenté les données, prévenu la fuite. Mais ensuite, nous avons testé sur de vrais scénarios clients."

**Le Choc :**
"Les textes courts ont échoué. Les erreurs ESL ont échoué. Les messages décontractés ont échoué. Notre modèle, qui performait parfaitement sur les données de validation, échouait dans le monde réel. C'était le plus grand défi de tous - l'écart entre la performance en laboratoire et la performance dans le monde réel."

**La Réponse :**
"Nous n'avons pas abandonné. Nous n'avons pas blâmé le modèle. Au lieu de cela, nous avons écouté ce que les échecs nous disaient. Nous avons créé une suite de tests complète avec 78 exemples du monde réel. Nous avons identifié chaque mode d'échec. Et nous les avons corrigés, un par un, grâce à une augmentation ciblée des données."

**La Croissance :**
"Ce test axé sur le client est devenu notre outil le plus précieux. Il a révélé des lacunes que nous n'aurions jamais trouvées autrement. Il nous a forcés à penser au-delà des métriques et à nous concentrer sur ce qui compte vraiment - comment le modèle performe pour les vrais utilisateurs."

**La Leçon :**
"Les relations clients ne concernent pas seulement la communication - il s'agit de tester avec de vrais scénarios. Le plus grand défi est de comprendre ce dont les clients ont réellement besoin, pas ce que vos métriques disent."

---

### La Fin (Rassemblement)

**Le Parcours :**
"Ce parcours nous a enseigné six leçons critiques :
1. Les grands jeux de données nécessitent une gestion mémoire intelligente
2. L'innovation signifie trouver des solutions pratiques, pas complexes
3. Les lacunes de données se révèlent grâce aux tests du monde réel
4. Les solutions rentables fonctionnent souvent mieux que les coûteuses
5. Une manipulation appropriée des données prévient les problèmes cachés
6. Les tests axés sur le client stimulent la vraie amélioration"

**Le Résultat :**
"Nous n'avons pas seulement construit un modèle - nous avons construit un système qui fonctionne dans le monde réel. Nous avons appris que le ML pour les entreprises ne concerne pas les algorithmes parfaits - il s'agit de résoudre de vrais problèmes avec des solutions pratiques, tester minutieusement et itérer basé sur les retours du monde réel."

**Le Message Clé :**
"Chaque défi technique auquel nous avons fait face nous a enseigné quelque chose de précieux. Chaque échec nous a rendus meilleurs. Et c'est ce que signifie vraiment construire du ML pour les entreprises - pas éviter les problèmes, mais les résoudre de manière significative."

**Conclusion :**
"Merci. Notre histoire continue alors que nous réentraînons avec des données augmentées et améliorons davantage. Le parcours ne se termine jamais - et c'est ce qui le rend excitant."

---

## Carte de Référence Rapide (pour le présentateur)

**01. Très Grand Jeu de Données - "Plantages mémoire sur 800k échantillons"**
- Histoire : Commencé avec des plantages, terminé avec 95% de réduction mémoire
- Clé : Traitement par lots + matrices creuses

**02. Innovation - "Entraînement par lots & HashingVectorizer"**
- Histoire : Méthodes traditionnelles échouées, l'innovation a sauvé la journée
- Clé : HashingVectorizer + entraînement par lots

**03. Jeu de données insuffisant - "Exemples ESL et textes courts manquants"**
- Histoire : 91% validation → 57% monde réel → augmentation des données
- Clé : 195 nouveaux exemples ESL

**04. Réduction des coûts - "Traitement CPU uniquement sur matériel standard"**
- Histoire : Rêves GPU → réalité CPU → fonctionne parfaitement
- Clé : Ingénierie intelligente plutôt que matériel coûteux

**05. Les prompts doivent être conservés - "Prévenir la fuite de données"**
- Histoire : Risque de fuite découvert → corrigé → résultats fiables
- Clé : Division basée sur les prompts

**06. Relations clients - "Les tests en conditions réelles ont révélé des lacunes"**
- Histoire : Pensé être terminé → testé → trouvé des lacunes → amélioré
- Clé : Tests axés sur le client stimulent l'amélioration

