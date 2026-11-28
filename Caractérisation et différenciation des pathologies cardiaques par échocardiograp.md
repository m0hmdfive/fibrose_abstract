# Caractérisation et différenciation des pathologies cardiaques par échocardiographie et intelligence artificielle





- **Volet médical et biologique** (sections 1 à 4) : anatomie, physiologie, mécanismes cellulaires du remodelage, pathologies cibles et tableau de diagnostic différentiel.
- **Problématique de recherche** autour des vrais verrous cliniques et des questions de recherche testables (section 5).
- **Table d’illustrations** avec lien, emplacement conseillé et remarque de licence (section 6).
- **Correction majeure sur les données** : CAMUS et EchoNet-Dynamic fournissent des segmentations, des volumes et des FEVG, mais aucune étiquette de type de cardiomyopathie. La classification ischémique / hypertrophique / dilatée du plan initial exige donc une autre source d’étiquettes (section 8).
- **Corrections de précision** : seuils de FEVG alignés sur les recommandations, remodelage concentrique défini par le RWT, distinction entre « stade » et « géométrie » ventriculaire.

## 1. Contexte et problématique médicale

L’échocardiographie transthoracique (ETT) est l’examen de première intention pour évaluer le cœur : non invasive, sans rayonnement, réalisable au lit du patient et peu coûteuse. Elle répond à trois questions cliniques : (i) quelles sont la taille des cavités et l’épaisseur des parois ? (ii) comment le cœur se contracte-t-il, globalement et segment par segment ? (iii) comment se remplit-il, et quel est l’état des valves (Doppler) ?

Trois difficultés rendent l’interprétation fragile :

1. **Le bruit speckle et la qualité d’image.** Le grain propre aux ultrasons floute les contours de l’endocarde. Certaines parois sont mal visibles selon la fenêtre acoustique, la morphologie du patient et l’appareil.
2. **La variabilité de l’opérateur.** Le tracé manuel des contours et le choix des images de fin de diastole et de fin de systole dépendent de l’expérience, et la FEVG varie d’un battement à l’autre en cas d’arythmie.
3. **Le chevauchement des phénotypes.** C’est la difficulté la plus importante pour ce projet : une FEVG basse s’observe dans la cardiomyopathie dilatée comme dans la cardiopathie ischémique, et un myocarde épaissi s’observe dans la cardiomyopathie hypertrophique, l’hypertension, la sténose aortique et l’amylose. Aucune mesure isolée ne tranche ; le cardiologue combine indices morphologiques, fonctionnels, cliniques et parfois génétiques ou issus de l’IRM.

**Pourquoi l’IA ?** Des travaux récents montrent que le deep learning appliqué à des vidéos d’échocardiographie atteint la précision d’experts sur la FEVG (erreur absolue moyenne de 4,1 % et AUC de 0,97 pour détecter une FEVG < 50 % dans EchoNet-Dynamic \[5\]). Un modèle dédié à l’hypertrophie ventriculaire (EchoNet-LVH) sépare l’amylose cardiaque (AUC 0,83) et la cardiomyopathie hypertrophique (AUC 0,98) des autres causes d’épaississement \[6\]. Ces résultats reposent sur des dizaines de milliers de vidéos étiquetées, ce qui conditionne le choix des données de notre projet.

**Problématique.** *Peut-on, à partir d’images échocardiographiques, extraire automatiquement des mesures morphologiques fiables (volumes, FEVG, épaisseurs) puis les utiliser, seules ou avec des descripteurs régionaux et de texture, pour différencier des pathologies cardiaques dont les signes se chevauchent, de façon explicable pour le clinicien ?*

## 2. Rappels anatomiques et physiologiques

### 2.1 Anatomie utile pour l’image

Le cœur comporte quatre cavités : oreillettes droite et gauche, ventricules droit et gauche. Le **ventricule gauche (VG)** pompe le sang vers la circulation systémique ; sa paroi se compose de l’endocarde (face interne, au contact du sang), du myocarde (muscle, composé de cardiomyocytes) et de l’épicarde (face externe). En vue apicale quatre cavités, on voit le septum interventriculaire, la paroi latérale, la pointe (apex), la valve mitrale et l’oreillette gauche. L’épaisseur pariétale normale du VG est de l’ordre de 6 à 10 mm chez l’adulte sain, avec des valeurs de référence dépendantes du sexe \[1\].

Au niveau cellulaire, le myocarde est formé de cardiomyocytes dont l’unité contractile est le **sarcomère** (filaments d’actine et de myosine, protéine géante titine), noyés dans une matrice de collagène et irrigués par les artères coronaires. Une mutation sarcomérique, une perte de cellules (infarctus) ou un excès de matrice (fibrose, dépôts) modifient donc directement l’image : épaisseur, taille de la cavité, contractilité, texture.

### 2.2 Le cycle cardiaque

Le cycle comporte quatre phases : relaxation isovolumique, remplissage (diastole), contraction isovolumique, éjection (systole). La **fin de diastole** correspond au volume maximal (VTD), la **fin de systole** au volume minimal (VTS). Le volume d’éjection est VTD − VTS et le débit cardiaque est le volume d’éjection multiplié par la fréquence cardiaque.

- **FEVG (%) = (VTD − VTS) / VTD × 100.**
- Selon la loi de Frank-Starling, un remplissage plus important augmente la force de contraction, dans certaines limites. La **précharge** (remplissage) et la **postcharge** (résistance à l’éjection, par exemple hypertension ou sténose aortique) modifient donc la FEVG sans que le muscle soit nécessairement malade. C’est une limite à signaler : la FEVG est un indicateur global et dépendant des conditions de charge.
- La contraction n’est pas seulement un rétrécissement de la cavité : elle associe raccourcissement longitudinal, épaississement radial et torsion. La déformation myocardique (strain longitudinal global) est un marqueur plus sensible que la FEVG, mais elle demande du speckle tracking et sort du périmètre de base du projet (extension possible).

### 2.3 Valeurs de référence à utiliser

Selon les recommandations ASE/EACVI 2015 \[1\], la FEVG normale est d’environ 52 à 72 % chez l’homme et 54 à 74 % chez la femme. Le seuil « FEVG ≥ 55 % = normale » du plan initial est donc une approximation. Pour l’insuffisance cardiaque, la classification ESC 2021 \[2\] distingue : FEVG ≤ 40 % (réduite), 41 à 49 % (modérément réduite), ≥ 50 % (préservée).

## 3. Physiopathologie : remodelage et pathologies cibles

### 3.1 Deux grandes voies de remodelage

- **Surcharge de pression** (hypertension, sténose aortique) : les cardiomyocytes ajoutent des sarcomères **en parallèle**, la paroi s’épaissit et la cavité reste petite ou normale. C’est l’**hypertrophie concentrique**.
- **Surcharge de volume ou perte de contractilité** (insuffisance mitrale, cardiomyopathie dilatée, post-infarctus) : les sarcomères s’ajoutent **en série**, la cavité se dilate et la paroi s’amincit relativement. C’est l’**hypertrophie excentrique** ou dilatation.

**Hypertrophie physiologique ou pathologique ?** Le cœur d’athlète présente une hypertrophie harmonieuse, réversible à l’arrêt de l’entraînement, avec fonction conservée et sans fibrose. L’hypertrophie pathologique s’accompagne de fibrose, de désorganisation cellulaire et, à terme, de dysfonction. Cette frontière est une source classique d’erreur de diagnostic.

### 3.2 Géométrie ventriculaire (à utiliser à la place de « stade précoce »)

Le plan initial assimilait le remodelage concentrique à un stade précoce. Or il s’agit d’une **géométrie**, pas d’un stade de la maladie. Elle se définit par deux indices \[1\] :

- **RWT** (épaisseur relative de paroi) = 2 × épaisseur de la paroi postérieure / diamètre télédiastolique du VG. Une valeur > 0,42 indique une géométrie concentrique.
- **Masse du VG** (formule cubique ASE) = 0,8 × 1,04 × \[(SIV + DTD + PP)³ − DTD³\] + 0,6 g, ramenée à la surface corporelle. L’hypertrophie est retenue au-delà d’environ 115 g/m² chez l’homme et 95 g/m² chez la femme (méthode linéaire).

Quatre profils en découlent : normal ; remodelage concentrique (RWT élevé, masse normale) ; hypertrophie concentrique (RWT et masse élevés) ; hypertrophie excentrique (RWT normal, masse élevée). La notion de **stade évolutif** relève plutôt de la classification ACC/AHA de l’insuffisance cardiaque (stades A à D) et de la FEVG.

### 3.3 Les pathologies cibles

**Cardiomyopathie hypertrophique (CMH).** Maladie le plus souvent génétique, de transmission autosomique dominante, liée à des variants de gènes sarcomériques (principalement MYH7 et MYBPC3) \[7\]. Elle associe désorganisation des cardiomyocytes, fibrose interstitielle et épaississement souvent asymétrique du septum, parfois avec obstruction de la voie d’éjection. La FEVG est normale ou élevée, la dysfonction est surtout diastolique. Le critère d’imagerie courant est une épaisseur pariétale maximale d’environ 15 mm non expliquée par les conditions de charge \[3\].

**Cardiomyopathie dilatée (CMD).** Dilatation du VG avec dysfonction systolique, non expliquée par une maladie coronaire ou des conditions de charge anormales. Les causes sont génétiques (notamment des variants tronquants de la titine), inflammatoires ou virales (myocardite), toxiques (alcool, anthracyclines), périnatales ou idiopathiques \[8\]. Image typique : cavité dilatée et plus sphérique, FEVG basse, insuffisance mitrale fonctionnelle.

**Cardiopathie ischémique.** L’occlusion d’une artère coronaire provoque la mort des cardiomyocytes en quelques heures ; le tissu nécrosé est remplacé par une cicatrice fibreuse. L’atteinte est **segmentaire** : hypokinésie, akinésie ou dyskinésie d’un territoire coronaire, segment aminci et plus échogène, puis dilatation progressive du VG (remodelage post-infarctus). Conséquence majeure pour l’IA : des mesures **globales** (FEVG, volumes) ne suffisent pas à la distinguer d’une CMD, il faut des descripteurs **régionaux**.

**Amylose cardiaque.** Dépôts extracellulaires de protéines mal repliées (transthyrétine, ATTR, ou chaînes légères, AL) dans le myocarde. Parois épaissies, cavité petite, FEVG longtemps conservée ; le strain longitudinal est typiquement altéré avec épargne relative de l’apex. Elle mime la CMH et reste sous-diagnostiquée, d’où l’intérêt de l’IA \[6\].

**Hypertension et sténose aortique.** Hypertrophie concentrique réactionnelle à la surcharge de pression. Le diagnostic différentiel avec la CMH nécessite des informations extérieures à l’image 2D (tension artérielle, gradient aortique en Doppler).

## 4. Tableau synthétique de différenciation

| Entité | Mécanisme biologique | Signature en échocardiographie 2D | Mesures utiles pour l’IA | Piège diagnostique |
| :-- | :-- | :-- | :-- | :-- |
| Cœur sain (dont cœur d’athlète) | Croissance harmonieuse des cardiomyocytes, sans fibrose | Parois et cavité normales ou modérément augmentées, FEVG normale | Volumes, épaisseur, RWT | Confusion avec une CMH débutante |
| Hypertension / sténose aortique | Surcharge de pression, sarcomères en parallèle | Hypertrophie concentrique, FEVG longtemps conservée | Épaisseur, RWT, masse | Imite la CMH ; besoin du Doppler |
| CMH | Variants sarcomériques, désorganisation, fibrose | Épaississement souvent asymétrique, cavité petite, FEVG normale ou élevée | Épaisseur maximale par segment, rapport septum / paroi postérieure | Distinguer de l’hypertension, de l’athlète et de l’amylose |
| CMD | Perte de contractilité, sarcomères en série | Cavité dilatée et sphérique, FEVG basse, parois fines | VTD, VTS, FEVG, indice de sphéricité | FEVG basse aussi dans l’ischémique |
| Cardiopathie ischémique | Nécrose, cicatrice, remodelage post-infarctus | Anomalies segmentaires de la cinétique, segments amincis, dilatation secondaire | Épaisseur et épaississement par segment, FEVG | Mesures globales insuffisantes ; l’apical ne couvre pas tous les segments |
| Amylose cardiaque | Dépôts de protéines mal repliées | Parois épaissies, cavité petite, FEVG conservée, strain altéré avec épargne apicale | Épaisseur, texture, strain | Mime la CMH ; confirmation par scintigraphie, biologie ou biopsie |

## 5. Verrous scientifiques et questions de recherche

### 5.1 Verrous liés à l’image

- **Speckle et qualité variable** : le jeu CAMUS lui-même souligne une grande hétérogénéité des réglages d’acquisition et des parois parfois non visibles \[4\].
- **Raccourcissement apical (foreshortening)** : une coupe apicale mal orientée sous-estime les volumes.
- **Choix des images de fin de diastole et de fin de systole**, et **arythmies** : une erreur sur ces deux instants se répercute sur la FEVG.
- **Changement de domaine** : un modèle entraîné sur un hôpital et un appareil se dégrade sur un autre.

### 5.2 Verrous cliniques et biologiques

- Phénotypes qui se chevauchent (section 4) : les mesures globales arrivent **tard** dans l’évolution et sont peu spécifiques.
- L’ischémie est régionale ; la CMH est souvent segmentaire ; une approche purement globale a donc un plafond de performance.
- **Pas de trajectoire sans données longitudinales** : projeter des patients dans un espace latent (PCA, auto-encodeur) à un instant donné révèle une structure phénotypique, pas une évolution dans le temps. Parler de « gradient de sévérité » plutôt que de « trajectoire d’évolution », sauf si des examens répétés sont disponibles.

### 5.3 Verrous liés aux données

- Les jeux publics d’échocardiographie sont étiquetés pour la **segmentation et la FEVG**, pas pour le **type de maladie** (section 8).
- Les étiquettes diagnostiques réelles proviennent du dossier clinique, de l’IRM ou de la génétique, pas de l’image seule : bruit d’étiquette à prévoir.
- Déséquilibre des classes et biais de population (centres américains et français, pas de données algériennes).

### 5.4 Questions de recherche et hypothèses

| Question | Hypothèse testable |
| :-- | :-- |
| Q1. La segmentation automatique donne-t-elle des volumes et une FEVG en accord avec les experts ? | Dice élevé et FEVG proche de celle des experts, comparable aux travaux publiés (Bland-Altman, ICC, erreur absolue moyenne) |
| Q2. Un vecteur de mesures interprétables (volumes, FEVG, épaisseur, RWT, sphéricité) sépare-t-il les pathologies ? | Bonne séparation CMH / CMD (profils opposés), mauvaise séparation CMD / ischémique |
| Q3. Des descripteurs régionaux et de texture améliorent-ils la différenciation ? | Gain surtout sur CMD / ischémique et CMH / amylose |
| Q4. Les explications (SHAP, Grad-CAM) sont-elles jugées cohérentes par un cardiologue ? | Évaluation qualitative sur un échantillon de cas, y compris les erreurs |

## 6. Illustrations : sources à télécharger

Les pages ci-dessous existent et ont été repérées lors de la préparation de ce plan ; **je n’ai pas pu vérifier chaque licence**. Avant toute reproduction dans le mémoire, ouvrir la page du fichier, lire la licence et citer l’auteur. En cas de doute, **redessiner la figure** (draw.io, Inkscape, Matplotlib) : c’est la solution la plus sûre.

| N° | Illustration | Où l’insérer | Source et lien | Licence / remarque |
| :-- | :-- | :-- | :-- | :-- |
| F1 | Anatomie du cœur et cavités | §2.1 | Wikimedia Commons, Heart diagram-en.svg (auteur ZooFari) : https://commons.wikimedia.org/wiki/File:Heart\_diagram-en.svg | Licence affichée sur la page ; SVG modifiable |
| F2 | Cycle cardiaque et diagramme de Wiggers | §2.2 | Wikimedia Commons, Wiggers Diagram.svg : https://commons.wikimedia.org/wiki/File:Wiggers\_Diagram.svg | CC BY-SA 2.5 ; attribuer xavax (SVG), d’après DanielChangMD et DestinyQx |
| F3 | Vue apicale quatre cavités (échographie, animation) | §2.1 et §7 | Commons : https://commons.wikimedia.org/wiki/File:Ultrasound\_of\_human\_heart\_apical\_4-cahmber\_view.gif (la faute de frappe « cahmber » fait partie du nom de fichier) | Vérifier la licence sur la page |
| F4 | Schéma de la vue apicale quatre cavités (P. Lynch) | §2.1 | AnatomyTool : https://anatomytool.org/node/59938 | Respecter la licence indiquée sur la page |
| F5 | Autres images et vidéos d’écho | §3 et §4 | Catégorie Commons Echocardiography : https://commons.wikimedia.org/wiki/Category:Echocardiography | Licence propre à chaque fichier |
| F6 | Cœur normal, hypertrophique et dilaté (schémas) | §3.3 | NHLBI : https://www.nhlbi.nih.gov/health/cardiomyopathy/types | Vérifier les conditions de réutilisation du NHLBI |
| F7 | Cœur sain et CMH, coupes comparées | §3.3 | Figure PMC : https://pmc.ncbi.nlm.nih.gov/articles/PMC3153638/figure/fig2 | Licence de l’article à vérifier |
| F8 | Architecture U-Net | §7.2 | Article de Ronneberger et al. : https://arxiv.org/abs/1505.04597 | Citer la source ou redessiner le schéma |
| F9 | Annotations CAMUS (endocarde, épicarde, oreillette) | §7 et §8 | Leclerc et al. 2019 : https://arxiv.org/abs/1908.06948 | Figure d’article : citer ; idéalement produire vos propres superpositions à partir des données |
| F10 | Chaîne de traitement d’EchoNet-Dynamic | §7 | Ouyang et al. 2020 : https://pmc.ncbi.nlm.nih.gov/articles/PMC8979576 | Citer l’article |
| F11 | Méthode de Simpson biplan | §7.3 | Lang et al. 2015 : https://www.asecho.org/wp-content/uploads/2015/01/ChamberQuantification2015.pdf | Droits ASE : demander l’autorisation ou redessiner |
| F12 | Exemples d’IRM par classe (ACDC) | §8 | Page du jeu : https://creatis.insa-lyon.fr/Challenge/acdc/databases.html | Citer Bernard et al. 2018 |

**Conseil** : les figures les plus convaincantes pour un jury seront celles que votre propre pipeline produit (image brute, masque prédit, volumes sur un cycle cardiaque, matrice de confusion, graphes SHAP), car elles évitent tout problème de droits.

## 7. Méthodologie révisée

Le principe en trois étapes (segmentation, quantification, classification) est conservé. Les points ci-dessous précisent ce qui doit être fait et ce qui change.

### 7.1 Prétraitement et contrôle qualité

- **Lecture et échelle physique.** Les vidéos d’EchoNet-Dynamic sont fournies au format AVI en 112 × 112 pixels, après conversion depuis le DICOM et dé-identification : la conversion pixels → millimètres par les métadonnées DICOM, prévue dans le plan initial, ne s’applique donc pas à ce jeu (ses volumes de référence sont fournis). Elle reste valable pour des DICOM locaux ; pour CAMUS, vérifier la résolution spatiale dans les fichiers fournis.
- **Débruitage du speckle.** Comparer un filtre anisotrope ou par ondelettes à l’absence de filtrage : les réseaux de segmentation absorbent souvent le speckle, l’apport du filtre doit être démontré par une ablation.
- **Augmentation de données.** Rotations légères, variations de gain et de contraste, bruit. Éviter les retournements horizontaux, qui produisent des orientations non standard.
- **Contrôle qualité.** Repérer et documenter les images mal cadrées, tronquées ou raccourcies avant d’entraîner.

### 7.2 Segmentation

- Modèle de référence : **nnU-Net** \[10\], qui se configure automatiquement, puis **U-Net** \[9\] implémenté avec PyTorch et MONAI \[11\] pour les variantes. Fonction de perte combinant Dice et entropie croisée.
- Évaluation : coefficient de Dice, distance de Hausdorff (HD95), erreur sur la surface. CAMUS propose un découpage en 10 plis de 50 patients \[4\] ; EchoNet-Dynamic un découpage entraînement / validation / test \[5\].
- Point de comparaison publié : un Dice de 0,92 pour le ventricule gauche dans EchoNet-Dynamic \[5\].
- **Règle absolue : découper par patient**, jamais par image ni par vidéo, pour éviter la fuite de données.

### 7.3 Quantification morphologique

1. **Instants de fin de diastole et de fin de systole** : sur une vidéo, ce sont le maximum et le minimum de l’aire du VG segmenté sur un cycle. Utiliser les images annotées de CAMUS comme vérité.
2. **Volumes par la méthode des disques (Simpson)** : V ≈ (π/4) × h × Σ aᵢ × bᵢ, où aᵢ et bᵢ sont les diamètres orthogonaux de chaque disque et h sa hauteur (grand axe / 20) \[1\]. Le **Simpson biplan** exige deux vues (apicale deux cavités et quatre cavités), disponibles dans CAMUS ; EchoNet-Dynamic ne contient que la vue quatre cavités, d’où une version monoplan.
3. **FEVG (%)** = (VTD − VTS) / VTD × 100.
4. **Validation** : accord avec les mesures des experts par graphes de Bland-Altman, coefficient de corrélation intraclasse et erreur absolue moyenne. CAMUS fournit des mesures de référence d’un cardiologue sur tout le jeu et de trois cardiologues sur un sous-ensemble de 50 patients \[4\], ce qui permet de situer l’erreur du modèle par rapport à la variabilité humaine.

### 7.4 Vecteur de caractéristiques

| Famille | Exemples | Remarque |
| :-- | :-- | :-- |
| Globales | VTD, VTS, FEVG, longueur du VG, indice de sphéricité (axe court / axe long), surface de l’oreillette gauche | Disponibles avec CAMUS et EchoNet-Dynamic |
| Géométrie et épaisseur | Épaisseur du myocarde, rapport septum / paroi latérale, RWT, masse estimée | La mesure standard d’épaisseur se fait en coupe parasternale grand axe, absente de CAMUS ; sur vue apicale, utiliser le masque du myocarde |
| Régionales | Épaisseur et épaississement par segment (modèle à 17 segments de l’AHA), asymétrie | Indispensables pour l’ischémique |
| Texture (radiomique) | Descripteurs d’intensité et de texture du myocarde | Optionnel ; peu harmonisés entre appareils, à utiliser avec prudence |

### 7.5 Classification supervisée

- **Référence à battre** : un classifieur à base de règles issues des recommandations (seuils de FEVG, RWT, épaisseur). Il montre ce que l’apprentissage automatique apporte réellement.
- Modèles : régression logistique, SVM, Random Forest, XGBoost ; éventuellement un CNN sur les images pour comparaison.
- Validation croisée stratifiée **par patient**, pondération des classes (plutôt que sur-échantillonnage avant découpage), intervalles de confiance par bootstrap, validation externe sur un jeu distinct de celui de l’entraînement.
- Métriques : AUC un contre tous, F1 macro, matrice de confusion, calibration. La matrice de confusion est la figure la plus parlante pour le diagnostic différentiel.

### 7.6 Approche non supervisée

PCA, UMAP ou auto-encodeur suivis d’un clustering (K-Means, DBSCAN) peuvent faire apparaître des sous-groupes phénotypiques et un gradient de sévérité. À moins de disposer d’examens répétés d’un même patient, ne pas présenter cette projection comme une trajectoire d’évolution (section 5.2).

### 7.7 Stades et sévérité

Définir la sévérité par des catégories reconnues plutôt que par un score inventé : FEVG réduite, modérément réduite ou préservée \[2\], profils de géométrie (section 3.2), et, si les données cliniques le permettent, stades A à D de l’insuffisance cardiaque.

### 7.8 Explicabilité

SHAP pour les modèles sur variables tabulaires \[13\], Grad-CAM pour les réseaux convolutifs \[12\]. Une carte de saillance n’est pas une preuve causale : la faire relire par un cardiologue sur un échantillon de cas corrects et d’erreurs (question Q4).

## 8. Données : ce que chaque jeu permet vraiment

| Jeu de données | Modalité et taille | Étiquettes disponibles | Usage dans le projet | Accès |
| :-- | :-- | :-- | :-- | :-- |
| **CAMUS** | Échographie 2D, 500 patients, vues 2 et 4 cavités, fin de diastole et de systole (CHU de Saint-Étienne) \[4\] | Contours du VG, du myocarde et de l’oreillette gauche ; FEVG de référence | Segmentation, volumes, Simpson biplan, FEVG | https://camus.creatis.insa-lyon.fr/challenge/ |
| **EchoNet-Dynamic** | 10 030 vidéos vue 4 cavités, 112 × 112 pixels (Stanford) \[5\] | FEVG, volumes télédiastolique et télésystolique, tracés du VG | Segmentation, FEVG, volumes, catégories de FEVG | Portail Stanford AIMI, accord d’utilisation pour la recherche non commerciale, lien de téléchargement non partageable ; DOI 10.71718/yqp5-y078 |
| **EchoNet-LVH** | Plus de 23 000 vidéos annotées selon l’article, vues parasternale grand axe et quatre cavités \[6\] | Mesures d’épaisseur (septum, paroi postérieure, diamètre). Vérifier si les étiquettes d’étiologie (amylose, CMH) sont dans la version publique | Épaisseur, hypertrophie ; pathologies si les étiquettes sont accessibles | Page du jeu sur le portail AIMI de Stanford (à vérifier) |
| **ACDC** | IRM cardiaque ciné, 150 patients, 5 groupes de 30 : sain, infarctus, CMD, CMH, anomalie du VD \[14\] | Diagnostic par groupe ; segmentations du VG, du VD et du myocarde pour 100 cas | Preuve de concept « mesures → classifieur » | https://creatis.insa-lyon.fr/Challenge/acdc/databases.html |
| **Données locales (CHU)** | DICOM d’échographies avec diagnostic confirmé | À définir : dossier, IRM, coronarographie, génétique | Validation externe, seule voie pour une vraie classification des pathologies en échographie | Accord du comité d’éthique, anonymisation |

**Conséquences sur le plan.**

- Dans l’article d’EchoNet-Dynamic, la « cardiomyopathie » désigne une FEVG basse (seuil de 50 %), pas un diagnostic étiologique \[5\]. Les deux jeux d’échographie principaux ne permettent donc pas d’entraîner un classifieur « ischémique / hypertrophique / dilatée ».
- **Stratégie recommandée.** (a) Segmentation, volumes et FEVG sur CAMUS et EchoNet-Dynamic. (b) Classification en catégories de FEVG et en profils de géométrie, faisable avec ces mêmes données. (c) Classification des pathologies sur ACDC comme preuve de concept : des travaux antérieurs ont obtenu environ 91 % de patients correctement classés avec un Random Forest sur des variables issues de la segmentation \[15\], mais en IRM, ce qui n’est pas transférable tel quel à l’échographie. (d) Rechercher dès la semaine 1 un petit jeu local ou EchoNet-LVH pour tester la différenciation en échographie.
- Ce choix est à valider avec le promoteur avant la phase 3 : c’est la décision qui conditionne la crédibilité des conclusions.

## 9. Environnement technique

| Catégorie | Outils | Rôle |
| :-- | :-- | :-- |
| Langage | Python 3.10+ | Standard de la data science médicale |
| Lecture de données | Pydicom, SimpleITK, nibabel (formats NIfTI) | DICOM, échelle physique, volumes 3D et séquences |
| Traitement d’images | OpenCV, scikit-image | Débruitage, contraste (CLAHE), morphologie |
| Deep learning | PyTorch, MONAI, nnU-Net | Segmentation, entraînement reproductible |
| Machine learning | scikit-learn, XGBoost, UMAP | Classification, clustering, projection |
| Explicabilité | SHAP, Grad-CAM | Transparence vis-à-vis du clinicien |
| Reproductibilité | Git, suivi d’expériences (MLflow ou équivalent), graines aléatoires fixées | Résultats vérifiables par le jury |
| Démonstration | Streamlit | Prototype interactif pour la soutenance |

## 10. Plan d’action révisé sur 20 semaines

| Semaines | Objectif | Livrables |
| :-- | :-- | :-- |
| 1 à 2 | Cadrage et décision sur les étiquettes | Périmètre validé avec un cardiologue ; demandes d’accès aux jeux ; choix de la stratégie de la section 8 ; revue de la littérature |
| 3 à 4 | Données et contrôle qualité | Pipeline de lecture, statistiques descriptives, découpage par patient, classifieur à base de règles |
| 5 à 9 | Segmentation et quantification | nnU-Net et U-Net, détection des instants clés, Simpson, validation par Bland-Altman |
| 10 à 15 | Caractéristiques et apprentissage | Variables globales et régionales, classification (catégories de FEVG, géométrie, pathologies sur ACDC ou données locales), clustering, analyse des erreurs |
| 16 à 18 | Explicabilité et validation | SHAP et Grad-CAM, relecture par un cardiologue, validation externe |
| 19 à 20 | Démonstration et finalisation | Prototype Streamlit, mémoire finalisé, soutenance |

La rédaction commence dès la semaine 3 (état de l’art, méthodes) pour éviter l’accumulation en fin de projet.

## 11. Éthique, limites et précautions

- **Statut de l’outil** : aide à la recherche et à la formation, pas un dispositif médical. Aucun usage clinique sans validation prospective et cadre réglementaire.
- **Données** : respecter les accords d’utilisation de chaque jeu (par exemple, ne pas redistribuer EchoNet-Dynamic) ; pour toute donnée locale, passer par un comité d’éthique et anonymiser.
- **Biais et généralisation** : les jeux publics viennent de centres américains et français ; dire explicitement que les performances ne sont pas garanties sur une population ou des appareils différents.
- **Honnêteté de l’évaluation** : pas de fuite entre apprentissage et test, rapport des échecs et des cas ambigus, comparaison systématique à une référence simple.
- **Limites de l’approche 2D** : pas de Doppler ni de strain dans le périmètre de base, donc pas d’évaluation de la fonction diastolique ni des valves ; à présenter comme perspective.

## 12. Références

1. Lang RM, Badano LP, Mor-Avi V, et al. Recommendations for cardiac chamber quantification by echocardiography in adults: an update from the ASE and the EACVI. *J Am Soc Echocardiogr* 2015 ; 28(1) : 1-39. doi:10.1016/j.echo.2014.10.003
2. McDonagh TA, Metra M, Adamo M, et al. 2021 ESC Guidelines for the diagnosis and treatment of acute and chronic heart failure. *Eur Heart J* 2021 ; 42 : 3599-3726.
3. Arbelo E, Protonotarios A, Gimeno JR, et al. 2023 ESC Guidelines for the management of cardiomyopathies. *Eur Heart J* 2023 ; 44 : 3503-3626.
4. Leclerc S, Smistad E, Pedrosa J, et al. Deep learning for segmentation using an open large-scale dataset in 2D echocardiography. *IEEE Trans Med Imaging* 2019. arXiv:1908.06948
5. Ouyang D, He B, Ghorbani A, et al. Video-based AI for beat-to-beat assessment of cardiac function. *Nature* 2020 ; 580 : 252-256. doi:10.1038/s41586-020-2145-8
6. Duffy G, Cheng PP, Yuan N, et al. High-throughput precision phenotyping of left ventricular hypertrophy with cardiovascular deep learning. *JAMA Cardiol* 2022. arXiv:2106.12511
7. Marian AJ, Braunwald E. Hypertrophic cardiomyopathy: genetics, pathogenesis, clinical manifestations, diagnosis, and therapy. *Circ Res* 2017 ; 121 : 749-770.
8. Weintraub RG, Semsarian C, Macdonald P. Dilated cardiomyopathy. *Lancet* 2017 ; 390 : 400-414.
9. Ronneberger O, Fischer P, Brox T. U-Net: convolutional networks for biomedical image segmentation. *MICCAI* 2015. arXiv:1505.04597
10. Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nat Methods* 2021 ; 18 : 203-211.
11. Cardoso MJ, et al. MONAI: an open-source framework for deep learning in healthcare. arXiv:2211.02701, 2022.
12. Selvaraju RR, et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. *ICCV* 2017. arXiv:1610.02391
13. Lundberg SM, Lee SI. A unified approach to interpreting model predictions. *NeurIPS* 2017. arXiv:1705.07874
14. Bernard O, Lalande A, Zotti C, et al. Deep learning techniques for automatic MRI cardiac multi-structures segmentation and diagnosis: is the problem solved? *IEEE Trans Med Imaging* 2018 ; 37(11) : 2514-2525. doi:10.1109/TMI.2018.2837502
15. Wolterink JM, Leiner T, Viergever MA, Išgum I. Automatic segmentation and disease classification using cardiac cine MR images. *STACOM* 2017. arXiv:1708.01141

*Les références 2, 3, 7, 8, 10 à 13 sont citées de mémoire : vérifier volumes et pages sur PubMed ou le site de l’éditeur avant dépôt. Les valeurs de référence de la section 2.3 et 3.2 sont à recouper avec les tableaux du document \[1\].*

### Illustrations associées aux références

Les illustrations ci-dessous sont fournies à titre académique. Elles illustrent les thèmes des références correspondantes et peuvent être remplacées par les figures originales des publications lors de la préparation finale.

#### Référence 1 — Quantification échocardiographique

![Échocardiographie bidimensionnelle et équipement](assets/references/ref-01-echocardiographie-machine.jpg)

*Source : Wikimedia Commons — échocardiographie bidimensionnelle.*

#### Référence 2 — Insuffisance cardiaque

![Échocardiographie en quatre cavités](assets/references/ref-02-echocardiographie-4-cavites.jpg)

*Source : Wikimedia Commons — Echocardiogram 4 chambers.*

#### Référence 3 — Cardiomyopathies

![Schéma échocardiographique du cœur](assets/references/ref-03-echocardiographie-ventricule-gauche.jpg)

*Source : Wikimedia Commons — diagramme échocardiographique cardiaque.*

#### Référence 4 — Segmentation échocardiographique

![Illustration de cardiomyopathie](assets/references/ref-04-cardiomyopathie.png)

*Source : Wikimedia Commons — illustration de cardiomyopathie.*

#### Référence 5 — Fonction ventriculaire gauche

![Échocardiographie en mode B d'une cardiomyopathie dilatée](assets/references/ref-05-cardiomyopathie-dilatee.jpg)

*Source : Wikimedia Commons — Dilated cardiomyopathy B-Mode.*

#### Référence 6 — Cardiomyopathie hypertrophique

![Illustration d'une cardiomyopathie hypertrophique](assets/references/ref-06-cardiomyopathie-hypertrophique.png)

*Source : Wikimedia Commons — Cardiomyopathy Hypertrophic.*

#### Référence 7 — Hypertrophie ventriculaire gauche

![Cardiomyopathie hypertrophique obstructive](assets/references/ref-07-hcm-obstructive.png)

*Source : Wikimedia Commons — Hypertrophic obstructive cardiomyopathy.*

#### Référence 8 — Cardiomyopathie dilatée

![Ventricule gauche non compacté en échocardiographie](assets/references/ref-08-ventricule-non-compacte.jpg)

*Source : Wikimedia Commons — Echocardiography of left ventricle in non-compacted cardiomyopathy.*

#### Référence 9 — Segmentation échocardiographique

![Échocardiographie 2D montrant une régurgitation mitrale](assets/references/ref-09-regurgitation-mitrale.jpg)

*Source : Wikimedia Commons — 2D Echocardiogram showing Mitral Regurgitation in PLAX view.*

#### Référence 10 — nnU-Net

![Échocardiographie M-mode du ventricule gauche](assets/references/ref-10-mode-m-ventricule.png)

*Source : Wikimedia Commons — M-mode echocardiogram of the left ventricle.*

#### Référence 11 — MONAI

![Échocardiographie transthoracique](assets/references/ref-11-transthoracique.jpg)

*Source : Wikimedia Commons — échocardiographie transthoracique.*

#### Référence 12 — Grad-CAM

![Exemple de cartes CAM et Grad-CAM](assets/references/ref-12-grad-cam.png)

*Source : Wikimedia Commons — CAM and Grad-CAM example.*

#### Référence 13 — SHAP

![Illustration de gradient utilisée pour l'imagerie cardiaque](assets/references/ref-13-mri-gradient.png)

*Source : Wikimedia Commons — Gradient of MRI heart image.*

#### Référence 14 — Segmentation cardiaque par IRM

![Gradient d'une image d'IRM cardiaque](assets/references/ref-14-mri-cardiac-gradient.png)

*Source : Wikimedia Commons — Gradient of MRI heart image.*

#### Référence 15 — Classification automatique cardiaque

![Échocardiographie en quatre cavités](assets/references/ref-15-echocardiographie-4-cavites.jpg)

*Source : Wikimedia Commons — Echocardiogram 4 chambers.*
