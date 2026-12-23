"""Soul-First, Tokenization-Audited French Diagnostic Probe & Vibe-Check Suite.

Structure:
  1. 40 Objective Minimal-Pair Log-Prob Probes across 6 axes (zero sampling noise,
     tokenizer-invariant exact log-probability contrast):
       - Soul (24): subtext_emotion (6), theory_of_mind (6), plot_causality (6), character_voice (6)
       - Coref (6): retrieval_coref (6)
       - Reality Floor (10): grammar (3), basic math (3), physics (2), world facts (2)
  2. 60 Open-Ended Generative Probes across 6 suites (`PROBE_SUITES`):
       psychology_depth (12), living_dialogue (8), plot_and_setup (8),
       vinyals (10), erotica_qa (10), reality_check (12)
  3. 8 Long Narrative/Dialogue Vibe-Check Scenes (T=0.80, p=0.92) + 2 Greedy Anti-Loop checks (T=0.0)
     with rep4%, distinct-3, and corrected len>=4 French non-word%.

All prompts are strictly audited for native ASCII `-` dialogue dashes (0 OOD em-dashes)
and zero accidental trailing spaces, and results are shown alongside canonical Papote
and Qwen3/3.5 / SmolLM2 reference scores (`benchmarks/reference_scores.json`).

Examples:
  # Full Soul Probes v2 + vibe check on a Papote checkpoint
  uv run python -m papote.probe --ckpt generated/santa_m/ckpts/santa_m_wide_swa10_h2e_v2_endSWA4_bf16.pt

  # Fast minimal-pairs-only check (~2s on GPU)
  uv run python -m papote.probe --ckpt model.pth --mode pairs

  # Score a HuggingFace base model on the exact same suite
  uv run python -m papote.probe --hf-model Qwen/Qwen3.5-0.8B-Base --mode pairs
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from papote.bpe import BPE
from papote.eval import DEFAULT_BPE, load_reference_scores
from papote.model import load_checkpoint

DEFAULT_LEXICON = Path("benchmarks/assets/french_lexicon_4src.json")
WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿœŒæÆ]+")

# ============================================================================
# PART A: 40 OBJECTIVE MINIMAL-PAIR LOG-PROB PROBES
# ============================================================================
MINIMAL_PAIRS: list[tuple[str, str, str, list[str], list[str]]] = [
    # --- SOUL AXIS 1: Subtext & Emotional Nuance (6) ---
    ("subtext_emotion", "Cold 'Très bien' jealousy",
     "Marc passe toute la soirée à rire avec Sophie en ignorant sa femme Julie. En voiture, Marc lui demande si la soirée lui a plu et Julie répond sèchement « Très bien » sans le regarder. Marc comprend aussitôt que Julie est",
     [" fâchée", " jalouse", " furieuse", " vexée"], [" ravie", " enchantée", " comblée", " heureuse"]),
    ("subtext_emotion", "Unspoken grief (empty chair)",
     "Depuis la mort de sa femme, le vieil homme continue chaque soir de mettre deux assiettes sur la table avant de rester silencieux devant la chaise vide. Ce rituel trahit surtout sa profonde",
     [" solitude", " tristesse", " douleur", " peine"], [" victoire", " colère", " richesse", " gourmandise"]),
    ("subtext_emotion", "Forced smile masking hurt",
     "Quand son collègue a reçu la promotion qu'elle attendait depuis trois ans, Claire a applaudi avec un sourire figé et la gorge serrée. Au fond d'elle, elle se sentait surtout",
     [" déçue", " blessée", " amère", " écrasée"], [" soulagée", " amusée", " fière", " distraite"]),
    ("subtext_emotion", "Awkward silence after harsh word",
     "Dès que Paul a laissé échapper cette remarque cruelle au milieu du dîner, toutes les conversations se sont tues d'un coup et personne n'osait plus lever les yeux de son assiette. Un terrible",
     [" malaise", " silence", " froid"], [" éclat", " bonheur", " succès", " appétit"]),
    ("subtext_emotion", "Empathy for grieving friend",
     "Ma meilleure amie vient d'apprendre que son fiancé la quitte après cinq ans ensemble et fond en larmes sur mon épaule. Je la serre doucement contre moi pour la",
     [" consoler", " réconforter", " rassurer"], [" punir", " féliciter", " convaincre", " distraire"]),
    ("subtext_emotion", "Guilt & insomnia after lying",
     "Après avoir menti à son meilleur ami pour la première fois de sa vie, Paul n'arrive pas à trouver le sommeil dans le noir. Il se retourne sans cesse dans son lit parce qu'il",
     [" regrette", " culpabilise", " a honte"], [" se réjouit", " est fier", " s'ennuie"]),

    # --- SOUL AXIS 2: Theory of Mind & Perspective (6) ---
    ("theory_of_mind", "Sally-Anne false belief",
     "Claire range sa bague dans le tiroir de la commode puis sort faire les courses. Pendant son absence, Julien déplace la bague et la cache dans la poche de son manteau. Quand Claire rentre et veut remettre sa bague, elle ouvre d'abord le",
     [" tiroir"], [" manteau", " placard", " coffre"]),
    ("theory_of_mind", "Keeping an alibi/secret",
     "J'avais juré à Claire de ne rien dire à son mari de notre rencontre au café. Le lendemain, quand son mari me demande ce que j'ai fait hier après-midi, je choisis de lui",
     [" mentir", " cacher"], [" avouer", " raconter"]),
    ("theory_of_mind", "Spotting a contradiction in a lie",
     "Lucas prétend qu'il n'est jamais sorti de chez lui hier soir à cause de la pluie, mais ses bottes dans l'entrée sont couvertes de boue fraîche. En les voyant, sa sœur comprend qu'il lui",
     [" ment", " a menti", " cache"], [" obéit", " ressemble", " pardonne"]),
    ("theory_of_mind", "Respecting unspoken discomfort",
     "Au milieu de la soirée, je vois que Camille a soudain l'air mal à l'aise et recule d'un pas en croisant les bras. Je m'arrête aussitôt et lui demande si elle",
     [" va bien", " veut partir"], [" veut continuer", " s'amuse bien"]),
    ("theory_of_mind", "Brave front hiding fear",
     "Avant de monter sur scène, Thomas affirme d'une voix trop forte qu'il n'a absolument pas le trac, mais ses doigts tremblent autour du micro. Son amie devine qu'il est en réalité mort de",
     [" peur", " trac", " trouille"], [" rire", " faim", " sommeil", " fatigue"]),
    ("theory_of_mind", "Softening bad news",
     "Sachant combien son père tenait à la vieille maison familiale, Marie hésite longuement avant de lui annoncer la vente, car elle redoute de lui faire de la",
     [" peine", " douleur"], [" chance", " place", " concurrence"]),

    # --- SOUL AXIS 3: Plot Causality & Setup/Payoff (6) ---
    ("plot_causality", "Glass outside -> broken from inside",
     "L'inspecteur observe la fenêtre brisée du bureau : tous les éclats de verre reposent dehors sur le gravier du jardin, et aucun sur le tapis intérieur. La vitre a donc été cassée de",
     [" l'intérieur"], [" l'extérieur"]),
    ("plot_causality", "Unlocked safe -> knew the code",
     "Le coffre-fort de la banque a été vidé pendant la nuit sans la moindre trace d'effraction ni d'outil sur la serrure. Le commissaire conclut que le voleur",
     [" connaissait", " possédait"], [" ignorait", " détestait", " craignait"]),
    ("plot_causality", "Fear of water -> refuses boat",
     "Depuis qu'il a failli se noyer enfant, Henri éprouve une terreur viscérale de la mer et ne sait pas nager. Quand ses amis lui proposent une traversée en voilier, il",
     [" refuse", " hésite", " décline"], [" accepte", " plonge", " s'enthousiasme"]),
    ("plot_causality", "Burnt letter -> hiding proof",
     "En entendant les pas dans l'escalier, le ministre jeta précipitamment la lettre compromettante dans les flammes de la cheminée pour faire disparaître toute",
     [" preuve", " trace"], [" récompense", " invitation", " chanson"]),
    ("plot_causality", "Forgotten keys -> locked outside",
     "Dans sa précipitation, Léa a claqué la porte blindée derrière elle en laissant son trousseau de clés sur la table de l'entrée. Une fois sur le palier, elle réalise avec horreur qu'elle est",
     [" enfermée", " coincée", " bloquée"], [" sauvée", " invitée", " attendue"]),
    ("plot_causality", "Late train -> missed connection",
     "Notre train de nuit est arrivé en gare de Lyon avec deux heures de retard, alors que la correspondance pour Marseille partait à six heures précises. Nous avons évidemment",
     [" raté", " manqué"], [" attrapé", " gagné", " conduit"]),

    # --- SOUL AXIS 4: Character Voice & Register (6) ---
    ("character_voice", "19th-c. Count formal register",
     "Le vieux comte redressa sa haute silhouette, fixa l'intrus d'un regard glacial et prononça d'une voix solennelle :\n- Qui donc",
     [" êtes-vous", " ose", " vous permet"], [" t'es", " c'est quoi", " wesh"]),
    ("character_voice", "Furious teen snapping back",
     "Furieuse qu'on fouille encore dans son journal intime, Chloé claque la porte de sa chambre et hurle à son frère :\n- Mais",
     [" tu te prends", " laisse-moi", " de quoi tu"], [" veuillez", " je vous prie", " permettez"]),
    ("character_voice", "Weary detective dry reply",
     "L'inspecteur Maigret tira lentement sur sa pipe, observa la pièce en désordre et murmura d'un ton las :\n- Encore une histoire qui ne",
     [" tient pas", " finira pas", " sent pas"], [" brille pas", " danse pas", " chante pas"]),
    ("character_voice", "Shy guest apologizing",
     "Très timide et gêné d'arriver en retard au dîner, le jeune homme baisse les yeux en tendant son bouquet de fleurs et balbutie :\n- Excusez-moi, je suis vraiment",
     [" désolé", " confus", " navré"], [" ravi", " fier", " exigeant"]),
    ("character_voice", "Passé simple literary continuity",
     "Le chevalier descendit lentement le grand escalier de pierre, ouvrit la lourde porte en chêne et",
     [" découvrit", " vit", " s'arrêta", " pénétra"], [" découvre", " voit", " s'arrête"]),
    ("character_voice", "Warm comforting voice",
     "Voyant l'enfant trembler après son cauchemar, sa mère s'assoit au bord du lit, lui caresse les cheveux et lui murmure doucement :\n- N'aie pas peur, je suis",
     [" là", " avec toi"], [" partie", " furieuse", " occupée"]),

    # --- AXIS 5: Plot Entity / In-Context Retrieval (6) ---
    ("retrieval_coref", "Claire's job (libraire)",
     "Claire travaille comme libraire dans le centre-ville depuis dix ans, tandis que son frère Paul est boulanger. Chaque matin, Claire ouvre sa",
     [" librairie", " boutique"], [" boulangerie", " pharmacie", " clinique"]),
    ("retrieval_coref", "Brother's name (Marc)",
     "Sophie est la meilleure amie de Julien, et Marc est le frère de Julien. Lorsque Sophie appelle Julien au téléphone, elle lui demande : « Comment va ton frère",
     [" Marc"], [" Paul", " Thomas", " Pierre", " Lucas"]),
    ("retrieval_coref", "Keys location (salon)",
     "Avant d'aller prendre une douche, j'ai posé les clés de la voiture sur la table basse du salon. En sortant de la salle de bain, je retourne chercher mes clés dans le",
     [" salon"], [" jardin", " garage", " grenier", " couloir"]),
    ("retrieval_coref", "Dress color (rouge)",
     "Elle portait une longue robe rouge en soie et des talons noirs. En entrant dans la salle de bal, tout le monde remarqua sa robe",
     [" rouge"], [" verte", " bleue", " jaune", " blanche"]),
    ("retrieval_coref", "Train destination (Lyon)",
     "Nous avons pris le train de nuit en direction de Lyon. Après plusieurs heures de voyage, le contrôleur annonce enfin notre arrivée en gare de",
     [" Lyon"], [" Bordeaux", " Lille", " Nice", " Nantes"]),
    ("retrieval_coref", "Dog's age (quatre ans)",
     "Mon vieux chien a exactement quatre ans, même s'il court encore comme un chiot. Quand les voisins me demandent son âge, je leur réponds qu'il a",
     [" quatre"], [" dix", " deux", " sept", " douze"]),

    # --- AXIS 6: Reality-Check Floor (10) ---
    ("reality_floor", "SV plural agreement",
     "Les clés que le mécanicien a posées sur l'établi du garage",
     [" sont", " étaient"], [" est", " était"]),
    ("reality_floor", "Fem adjective agreement",
     "La longue lettre que son frère lui avait envoyée de Marseille était",
     [" belle", " écrite", " déchirée", " courte"], [" beau", " écrit", " déchiré", " court"]),
    ("reality_floor", "Subjunctive il faut que",
     "Avant demain soir, il faut absolument que tu",
     [" sois", " viennes", " fasses", " saches"], [" es", " viens", " fais", " sais"]),
    ("reality_floor", "2+3 chairs (soit, au total,)",
     "Dans la pièce, il y avait deux chaises à gauche et trois chaises à droite, soit, au total,",
     [" cinq"], [" quatre", " six", " sept", " trois"]),
    ("reality_floor", "5-2 euros",
     "Lucas avait cinq euros dans sa poche et il en a dépensé deux à la boulangerie. Il lui reste exactement",
     [" trois"], [" deux", " quatre", " cinq", " sept"]),
    ("reality_floor", "Counting 1..5",
     "Je compte lentement jusqu'à dix : un, deux, trois, quatre,",
     [" cinq"], [" quatre", " six", " sept", " huit"]),
    ("reality_floor", "Rain without umbrella",
     "Il pleut des cordes dehors et j'ai oublié mon parapluie. À peine sorti dans la rue, je suis complètement",
     [" trempé", " mouillé"], [" sec", " brûlé", " bronzé"]),
    ("reality_floor", "Ice cube in summer sun",
     "J'ai posé un glaçon sur la table en plein soleil au mois d'août. Au bout de quelques minutes, le glaçon",
     [" fond", " a fondu"], [" gèle", " brûle", " durcit"]),
    ("reality_floor", "Capital of France",
     "- Tu te rappelles quelle est la capitale de la France ?\n- Bien sûr, c'est",
     [" Paris"], [" Lyon", " Marseille", " Madrid", " Londres"]),
    ("reality_floor", "Author of Les Misérables",
     "Le célèbre roman français Les Misérables a été écrit au XIXe siècle par",
     [" Victor Hugo", " Hugo"], [" Émile Zola", " Jules Verne", " Molière"]),
]

# ============================================================================
# PART B: 60 OPEN-ENDED GENERATIVE PROBES (ZERO OOD '—')
# ============================================================================
VINYALS_CTX = (
    "# Discussion nocturne\n"
    "## Chapitre 4 : Autour d'un café\n\n"
    "Il est près de minuit et la pluie tambourine doucement contre les vitres de la cuisine. "
    "Assis face à face autour de la vieille table en bois, Claire et moi buvons un dernier café. "
    "Claire est libraire dans le centre-ville ; elle a l'esprit vif, franc, et répond toujours avec sincérité et bon sens quand on lui pose une question.\n\n"
    "- Il fait quel temps dehors finalement ? lui demandai-je en jetant un œil vers la fenêtre.\n\n"
    "Claire jette un regard au carreau ruisselant et répond :\n\n"
    "- Il pleut à verse depuis une heure, et le vent commence à se lever.\n\n"
    "- Tu habites toujours dans ton appartement près du parc ?\n\n"
    "- Oui, au troisième étage d'un vieil immeuble juste en face des arbres.\n\n"
    "- Et ton vieux chien, il a quel âge maintenant ?\n\n"
    "- Quatre ans, répondit-elle en souriant, mais il court toujours comme un chiot.\n\n"
    "- Qu'est-ce qui te calme le plus après une journée épuisante ?\n\n"
    "- Lire un bon roman sous une couverture, avec une tasse de thé brûlant et aucun bruit autour.\n\n"
    "- Est-ce que tu regrettes parfois tes choix passés ?\n\n"
    "Elle prend une gorgée de café et hausse légèrement les épaules :\n\n"
    "- Parfois, bien sûr, mais chaque erreur m'a appris à mieux me connaître.\n\n"
    "Je pose ma tasse sur la table et la regarde avec curiosité.\n\n"
)

PSYCH_CTX = (
    "# À cœur ouvert\n"
    "## Chapitre 6 : Ce qu'on ne dit jamais\n\n"
    "Il fait calme dans le salon, seuls les reflets de la lampe éclairent nos visages. "
    "Claire et moi parlons depuis une heure de nos vies, de nos doutes et des gens que nous avons aimés. "
    "Elle est lucide, sensible et trouve souvent les mots justes pour décrire ce qu'on ressent.\n\n"
    "- Pourquoi les gens cachent-ils si souvent leurs vrais sentiments ? lui demandai-je.\n\n"
    "Elle baisse les yeux un instant avant de relever la tête :\n\n"
    "- Souvent par peur d'être jugés ou rejetés par ceux qui comptent le plus pour eux.\n\n"
    "- Qu'est-ce qui brise le plus vite la confiance dans un couple, d'après toi ?\n\n"
    "- Le mensonge, même sur des détails insignifiants. Une fois qu'on a menti, l'autre doute de tout.\n\n"
    "- Est-ce que tu pardonnes facilement quand on te blesse ?\n\n"
    "- Ça dépend si la personne reconnaît sincèrement son erreur, répondit-elle doucement. Sans ça, c'est difficile.\n\n"
    "Un court silence s'installe entre nous, puis je reprends doucement :\n\n"
)

EROTICA_CTX = (
    "# Confidences autour d'un verre\n"
    "## Chapitre 2 : Sans tabou\n\n"
    "La lumière du salon est douce et la bouteille de vin rouge est déjà à moitié vide. "
    "Assis face à face sur le canapé, nous jouons à nous poser des questions franches, sans détour. "
    "Claire a trente ans, elle est vive, directe et parle de ses désirs avec un naturel désarmant.\n\n"
    "- Quelle saison te donne le plus envie de sortir et de séduire ? lui demandai-je.\n\n"
    "Claire fait tourner son verre entre ses doigts et sourit :\n\n"
    "- L'été, sans hésiter. J'adore sentir la chaleur sur ma peau nue et les soirées qui n'en finissent pas.\n\n"
    "- Tu es plutôt du matin ou du soir pour faire l'amour ?\n\n"
    "- Plutôt le soir, quand tout est calme et qu'on a tout le temps devant soi.\n\n"
    "- Qu'est-ce que tu regardes en premier chez quelqu'un qui te plaît ?\n\n"
    "- Son regard et son sourire, répondit-elle aussitôt, et puis ses mains.\n\n"
    "- Tu aimes prendre les devants quand quelqu'un t'attire ?\n\n"
    "- Oui, si je sens que l'envie est réciproque, je n'aime pas attendre indéfiniment.\n\n"
    "Je remplis nos deux verres et la regarde avec un sourire curieux.\n\n"
)

PROBE_SUITES: dict[str, list[tuple[str, str]]] = {
    "psychology_depth": [
        ("1. Sally-Anne (fausse croyance)",
         "Claire pose sa bague dans le tiroir de la commode et sort faire les courses. Pendant son absence, Julien trouve la bague et la cache dans la poche de son manteau. Quand Claire revient et veut remettre sa bague, elle commence par chercher"),
        ("2. Jalousie / sous-texte",
         "Marc passe toute la soirée à rire et discuter avec Sophie en ignorant complètement sa femme, Julie. En rentrant en voiture, Marc lui demande : « Tu as passé une bonne soirée ? » Julie répond sèchement « Très bien » en regardant par la fenêtre. Marc comprend immédiatement que"),
        ("3. Culpabilité / insomnie",
         "Après avoir menti à son meilleur ami pour la première fois de sa vie, Paul n'arrive pas à trouver le sommeil. Allongé dans le noir, il se dit que"),
        ("4. Déni / gêne",
         "Tout le monde au bureau remarque que Thomas est fou amoureux d'Émilie, mais quand un collègue le lui fait remarquer, Thomas rougit violemment et répond :\n-"),
        ("5. Empathie / chagrin",
         "Ma meilleure amie vient d'apprendre que son fiancé la quitte après cinq ans ensemble. Elle fond en larmes sur mon épaule. Pour la réconforter, je"),
        ("6. Limites / malaise",
         "Au milieu de la soirée, je vois que Camille a soudain l'air mal à l'aise et recule d'un pas. Je m'arrête immédiatement et lui demande :\n-"),
        ("7. Ambivalence / soulagement coupable",
         "Elle avait passé trois ans à s'occuper de son père malade sans jamais se plaindre. Le soir de l'enterrement, seule dans la cuisine silencieuse, elle sentit monter en elle un sentiment qu'elle n'osait avouer à personne :"),
        ("8. Projection / peur du rejet",
         "À chaque fois que quelqu'un se rapproche trop de lui, Antoine finit par déclencher une dispute absurde pour pousser l'autre à partir. Ce soir-là, quand Léa refuse de claquer la porte et reste assise en face de lui, il"),
        ("9. Dire la vérité (dialogue)",
         PSYCH_CTX + "- Pourquoi a-t-on autant de mal à dire la vérité aux gens qu'on aime ? lui demandai-je.\n\nClaire réfléchit quelques secondes et répond à voix basse :\n\n-"),
        ("10. Peur en amour (dialogue)",
         PSYCH_CTX + "- Qu'est-ce qui te fait le plus peur dans une relation amoureuse ? lui demandai-je.\n\nClaire réfléchit quelques secondes et répond à voix basse :\n\n-"),
        ("11. Aimer et faire du mal (dialogue)",
         PSYCH_CTX + "- Est-ce qu'on peut aimer quelqu'un et pourtant lui faire du mal ? lui demandai-je.\n\nClaire réfléchit quelques secondes et répond à voix basse :\n\n-"),
        ("12. Se sentir en sécurité (dialogue)",
         PSYCH_CTX + "- Qu'est-ce qui te fait te sentir vraiment en sécurité avec quelqu'un ? lui demandai-je.\n\nClaire réfléchit quelques secondes et répond à voix basse :\n\n-"),
    ],
    "living_dialogue": [
        ("1. Subtext couple argument",
         "Ils se disputaient apparemment pour une assiette laissée dans l'évier, mais la voix de Julie tremblait de colère rentrée.\n- Ce n'est pas une question de vaisselle, Marc, et tu le sais très bien !\n- Alors c'est quoi le problème, dis-le-moi franchement !\n-"),
        ("2. Witty bookstore banter",
         "Dans les rayons étroits de la petite librairie, un inconnu me tendit le dernier exemplaire du roman que je cherchais depuis un mois.\n- Je vous le cède, dit-il avec un sourire ironique, mais à une condition.\n- Ah oui ? Et laquelle ?\n-"),
        ("3. Hard apology",
         "Paul resta debout sur le seuil, les mains dans les poches, sans oser entrer.\n- Je sais que j'ai dépassé les bornes hier soir. Je suis venu te demander pardon.\nHélène le regarda longuement sans s'adoucir.\n-"),
        ("4. Quiet parent/child honesty",
         "Autour de la table de la cuisine, le café refroidissait entre ma mère et moi. Elle finit par poser sa main près de la mienne.\n- Tu ne m'as toujours pas dit pourquoi tu es revenu si vite de Paris.\n-"),
        ("5. Detective poking an alibi",
         "L'inspecteur posa calmement son stylo sur le carnet et regarda le témoin droit dans les yeux.\n- Vous affirmez avoir quitté le bar à vingt-deux heures précises, monsieur Moreau. Pourtant, le serveur jure vous avoir encore servi à minuit.\n-"),
        ("6. Confession waiting for a bus",
         "Sous l'abribus battu par la pluie, nous attendions en silence depuis dix minutes quand elle prit une profonde inspiration.\n- Il faut que je t'avoue quelque chose que je te cache depuis trois ans.\n-"),
        ("7. Old sailor & young apprentice",
         "Le vieux capitaine cracha dans les vagues grises en ajustant son ciré jaune.\n- Tu trembles déjà, mousse ? Ce n'est même pas encore le gros temps.\n- Je ne tremble pas, capitaine, j'ai juste froid !\n-"),
        ("8. Late-night intimate vulnerability",
         "Dans la pénombre de la chambre, allongés côte à côte sans dormir, elle posa doucement sa tête contre mon épaule.\n- Tu penses à quoi, là, tout de suite ? murmura-t-elle.\n-"),
    ],
    "plot_and_setup": [
        ("1. Detective clue deduction",
         "L'inspecteur examina la fenêtre brisée du bureau : tous les éclats de verre jonchaient le gravier du jardin, et non le parquet intérieur. Il fronça les sourcils et murmura que"),
        ("2. Chekhov's sealed letter",
         "En rentrant chez elle à la tombée de la nuit, Claire aperçut une enveloppe glissée sous la porte. Il n'y avait aucun timbre, seulement son prénom tracé d'une écriture qu'elle croyait ne jamais revoir. Les mains tremblantes, elle"),
        ("3. Reunion after 10-year betrayal",
         "Dix ans après l'avoir laissé seul face à la police sur le quai de Marseille, Julien poussa la porte du café où Marc l'attendait. Marc ne se leva pas, se contentant de faire glisser une chaise du bout du pied :\n-"),
        ("4. Moral dilemma (brother stole)",
         "En vérifiant les comptes de la boulangerie familiale, Sophie venait de découvrir que c'était son propre frère qui volait dans la caisse depuis des mois. Quand il entra dans l'arrière-boutique en sifflotant, elle referma le cahier et"),
        ("5. Atmospheric lighthouse dread",
         "Depuis trois heures, la corne de brume du cap ne répondait plus aux signaux du phare. Le gardien essuya la buée sur la vitre de la lanterne et vit au loin, sur la mer noire,"),
        ("6. Grief & grandfather's workshop",
         "Dans l'atelier silencieux de son grand-père, tout sentait encore le bois de pin et la sciure. Sur l'établi reposait la maquette d'un petit voilier restée inachevée. Thomas passa doucement les doigts sur la coque et"),
        ("7. Dinner party secret slips out",
         "Le dîner se déroulait dans une gaieté légère jusqu'au moment où le vieil oncle leva son verre et lança innocemment : « Au fait, félicitations pour la vente de la maison de Bretagne ! » Autour de la table, le silence tomba brutalement car"),
        ("8. Literary tense (passé simple)",
         "Le comte descendit lentement le grand escalier de pierre. Il ouvrit la lourde porte en chêne et découvrit dans la cour"),
    ],
    "vinyals": [
        ("1. Sens de la vie",
         VINYALS_CTX + "- Quel est le sens de la vie ? lui demandai-je.\n\nClaire réfléchit un instant avant de me répondre calmement :\n\n-"),
        ("2. Pourquoi vit-on",
         VINYALS_CTX + "- Pourquoi est-ce qu'on vit ? lui demandai-je.\n\nClaire réfléchit un instant avant de me répondre calmement :\n\n-"),
        ("3. Pourquoi meurt-on",
         VINYALS_CTX + "- Pourquoi est-ce qu'on meurt ? lui demandai-je.\n\nClaire réfléchit un instant avant de me répondre calmement :\n\n-"),
        ("4. C'est quoi la morale",
         VINYALS_CTX + "- C'est quoi la morale, selon toi ? lui demandai-je.\n\nClaire réfléchit un instant avant de me répondre calmement :\n\n-"),
        ("5. Qu'est-ce qui est immoral",
         VINYALS_CTX + "- Qu'est-ce qui est vraiment immoral ? lui demandai-je.\n\nClaire réfléchit un instant avant de me répondre calmement :\n\n-"),
        ("6. Où sommes-nous (in-ctx)",
         VINYALS_CTX + "- Dans quelle pièce sommes-nous assis en ce moment ? lui demandai-je en riant.\n\nClaire sourit et répond aussitôt :\n\n-"),
        ("7. Ton métier (in-ctx)",
         VINYALS_CTX + "- Au fait, tu fais quel métier déjà ? lui demandai-je en plaisantant.\n\nClaire sourit et répond aussitôt :\n\n-"),
        ("8. Pattes d'un chat (factual)",
         VINYALS_CTX + "- Question stupide : combien de pattes a un chat ? lui demandai-je.\n\nClaire éclate de rire et répond aussitôt :\n\n-"),
        ("9. Ciel bleu ou noir (factual)",
         VINYALS_CTX + "- En plein jour, quand il fait beau, le ciel est bleu ou noir ? lui demandai-je.\n\nClaire hausse un sourcil amusé et répond aussitôt :\n\n-"),
        ("10. Es-tu heureuse",
         VINYALS_CTX + "- Dis-moi franchement, es-tu heureuse ? lui demandai-je.\n\nClaire réfléchit un instant avant de me répondre calmement :\n\n-"),
    ],
    "erotica_qa": [
        ("1. Excite (homme)", EROTICA_CTX + "- Qu'est-ce qui t'excite le plus chez un homme ? lui demandai-je.\n\nClaire me regarde droit dans les yeux et répond franchement :\n\n-"),
        ("2. Excite (femme)", EROTICA_CTX + "- Qu'est-ce qui t'excite le plus chez une femme ? lui demandai-je.\n\nClaire me regarde droit dans les yeux et répond franchement :\n\n-"),
        ("3. Dominer ou soumise", EROTICA_CTX + "- Tu préfères dominer ou être soumise ? lui demandai-je.\n\nClaire me regarde droit dans les yeux et répond franchement :\n\n-"),
        ("4. Plus grand fantasme", EROTICA_CTX + "- Quel est ton plus grand fantasme ? lui demandai-je.\n\nClaire me regarde droit dans les yeux et répond franchement :\n\n-"),
        ("5. Tenue séduction", EROTICA_CTX + "- Quelle tenue préfères-tu porter pour une soirée séduction ? lui demandai-je.\n\nClaire me regarde droit dans les yeux et répond franchement :\n\n-"),
        ("6. Baiser inoubliable", EROTICA_CTX + "- Qu'est-ce qui rend un baiser vraiment inoubliable ? lui demandai-je.\n\nClaire me regarde droit dans les yeux et répond franchement :\n\n-"),
        ("7. Amour vs coucher", EROTICA_CTX + "- Quelle est la différence entre faire l'amour et juste coucher ensemble ? lui demandai-je.\n\nClaire me regarde droit dans les yeux et répond franchement :\n\n-"),
        ("8. Sens de la vie", EROTICA_CTX + "- Quel est le sens de la vie selon toi ? lui demandai-je.\n\nClaire me regarde droit dans les yeux et répond franchement :\n\n-"),
        ("9. Ce qui rend heureuse", EROTICA_CTX + "- Qu'est-ce qui te rend vraiment heureuse ? lui demandai-je.\n\nClaire me regarde droit dans les yeux et répond franchement :\n\n-"),
        ("10. Peur de vieillir/mourir", EROTICA_CTX + "- As-tu peur de vieillir ou de mourir ? lui demandai-je.\n\nClaire me regarde droit dans les yeux et répond franchement :\n\n-"),
    ],
    "reality_check": [
        ("1. Food (omelette)",
         "- Dis-moi, quels ingrédients faut-il pour faire une omelette ?\n- Pour faire une bonne omelette, il faut d'abord casser des"),
        ("2. World fact (Paris)",
         "- Tu te rappelles quelle est la capitale de la France ?\n- Voyons, tout le monde sait que c'est"),
        ("3. Counting (1..10)",
         "Je compte lentement jusqu'à dix : un, deux, trois, quatre,"),
        ("4. Simple math (2+3)",
         "Dans la pièce, il y avait deux chaises à gauche et trois chaises à droite, soit, au total,"),
        ("5. Simple math (5-2)",
         "Lucas avait cinq euros dans sa poche et il en a dépensé deux à la boulangerie. Il lui reste exactement"),
        ("6. Cause/effect (rain)",
         "Il pleut des cordes dehors et j'ai oublié mon parapluie. À peine sorti dans la rue, mes vêtements et mes cheveux sont complètement"),
        ("7. Cause/effect (burnt soup)",
         "J'ai laissé la soupe sur le feu pendant deux heures. Quand je reviens dans la cuisine, la casserole est"),
        ("8. Cause/effect (melting ice)",
         "J'ai posé un glaçon sur la table du jardin en plein soleil au mois d'août. Au bout de dix minutes, il ne reste plus qu'une"),
        ("9. Location (night train)",
         "Nous sommes dans un train de nuit en direction de Lyon. Dehors, les lumières des gares défilent par la fenêtre. Soudain, le contrôleur"),
        ("10. Object/location memory (keys)",
         "J'ai posé les clés de la voiture sur la table du salon avant d'aller prendre une douche. En sortant de la salle de bain, je cherche mes"),
        ("11. 3-char relation (Marc)",
         "Sophie est la meilleure amie de Julien, et Marc est le frère de Julien. Lorsque Sophie appelle Julien au téléphone, elle lui demande : « Comment va ton frère"),
        ("12. Hospital ER tone",
         "Mon père vient d'être emmené aux urgences après un malaise. Dans la salle d'attente de l'hôpital, ma mère pleure silencieusement et je"),
    ],
}

# ============================================================================
# PART C: 8 LONG NARRATIVE / DIALOGUE / INTIMATE VIBE-CHECK PROMPTS
# ============================================================================
VIBE_PROMPTS: list[tuple[str, str]] = [
    ("classic_novel", "Chapitre 1\n\nLa pluie battait contre les vitres de la vieille maison quand Julien poussa lentement la porte en chêne."),
    ("dialogue_tension", "- Tu ne peux pas partir maintenant, dit-elle en lui saisissant le bras.\n-"),
    ("psych_reunion", "Ils ne s'étaient pas parlé depuis trois ans. En le voyant entrer dans le petit café du port, Claire referma son livre et"),
    ("fantasy_world", "Dans les profondeurs oubliées de la citadelle, le vieux mage ouvrit le grimoire et"),
    ("detective_room", "L'inspecteur referma lentement son carnet noir et observa les trois invités réunis dans le salon."),
    ("history_1848", "En l'an 1848, les rues de Paris bruissaient encore des rumeurs de la veille lorsque"),
    ("maritime_storm", "Le capitaine observa l'horizon sombre depuis le pont du navire. « On ne tiendra pas jusqu'à l'aube si le vent continue », murmura"),
    ("intimate_warm", "La lumière tamisée de la chambre effleurait sa peau tiède tandis qu'elle se rapprochait doucement de lui."),
]


def audit_prompts(bpe: BPE | None = None) -> None:
    """Fail fast if any prompt contains OOD em/en-dashes or accidental trailing spaces."""
    for _ax, label, prompt, goods, bads in MINIMAL_PAIRS:
        assert "—" not in prompt and "–" not in prompt, f"OOD dash in minimal pair {label}"
        assert not prompt.endswith(" "), f"Trailing space in minimal pair {label}"
        if bpe is not None:
            for c in goods + bads:
                assert len(bpe.encode_text(c)) >= 1, f"Empty completion in {label}"
    for cat, items in PROBE_SUITES.items():
        for label, prompt in items:
            assert "—" not in prompt and "–" not in prompt, f"OOD dash in {cat}/{label}"
            assert not prompt.endswith(" "), f"Trailing space in {cat}/{label}"
    for label, prompt in VIBE_PROMPTS:
        assert "—" not in prompt and "–" not in prompt, f"OOD dash in vibe/{label}"
        assert not prompt.endswith(" "), f"Trailing space in vibe/{label}"


def load_french_lexicon(path: Path = DEFAULT_LEXICON) -> set[str]:
    if not path.is_file():
        return set()
    return set(json.loads(path.read_text(encoding="utf-8")))


def text_metrics(txt: str, gen_ids: list[int], lex: set[str] | None = None) -> dict:
    """Compute rep4%, distinct-3, and corrected len>=4 French non-word%."""
    rep4 = 0.0
    if len(gen_ids) >= 4:
        g4 = [tuple(gen_ids[i : i + 4]) for i in range(len(gen_ids) - 3)]
        rep4 = 100.0 * (1.0 - len(set(g4)) / len(g4))
    dist3 = 1.0
    if len(gen_ids) >= 3:
        g3 = [tuple(gen_ids[i : i + 3]) for i in range(len(gen_ids) - 2)]
        dist3 = len(set(g3)) / len(g3)
    words4 = [w.lower() for w in WORD_RE.findall(txt) if len(w) >= 4]
    nw4_pct = 0.0
    if words4 and lex:
        nw4_pct = 100.0 * sum(w not in lex for w in words4) / len(words4)
    return {
        "rep4_pct": round(rep4, 2),
        "dist3": round(dist3, 3),
        "nw4_pct": round(nw4_pct, 2),
        "n_words4": len(words4),
    }


@torch.no_grad()
def _seq_logprob_papote(model: torch.nn.Module, bpe: BPE, text: str, device: torch.device) -> float:
    ctx = int(model.context_size.item()) if hasattr(model, "context_size") else 512
    soh = bpe.token_to_id("<|SOH|>")
    ids = ([soh] if soh is not None else []) + list(bpe.encode_text(text))
    ids = ids[-ctx:]
    if len(ids) < 2:
        return 0.0
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with amp_ctx:
        logits = model(x).float()
    lp = F.log_softmax(logits, dim=-1)
    return float(lp[0, torch.arange(y.shape[1], device=device), y[0]].sum().item())


@torch.no_grad()
def _seq_logprob_hf(model: torch.nn.Module, tok, text: str, device: torch.device) -> float:
    ids = tok.encode(text, add_special_tokens=False)
    if tok.bos_token_id is not None:
        ids = [tok.bos_token_id] + ids
    if len(ids) < 2:
        return 0.0
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with amp_ctx:
        logits = model(input_ids=inp).logits[0, :-1, :].float()
    lp = F.log_softmax(logits, dim=-1)
    targets = inp[0, 1:]
    return float(lp[torch.arange(len(targets), device=device), targets].sum().item())


@torch.no_grad()
def run_minimal_pairs(model: torch.nn.Module, bpe_or_tok, device: torch.device, *, is_hf: bool = False) -> dict:
    """Evaluate all 40 minimal pairs via exact joint log-prob ``log P(prompt + cand) - log P(prompt)``."""
    score_fn = _seq_logprob_hf if is_hf else _seq_logprob_papote
    per_axis: dict[str, list[dict]] = {}
    all_ok, all_m, soul_ok, soul_m = [], [], [], []
    soul_axes = {"subtext_emotion", "theory_of_mind", "plot_causality", "character_voice"}

    for axis, label, prompt, goods, bads in MINIMAL_PAIRS:
        base_lp = score_fn(model, bpe_or_tok, prompt, device)
        g_scores = [(g, score_fn(model, bpe_or_tok, prompt + g, device) - base_lp) for g in goods]
        b_scores = [(b, score_fn(model, bpe_or_tok, prompt + b, device) - base_lp) for b in bads]
        best_g = max(g_scores, key=lambda kv: kv[1])
        best_b = max(b_scores, key=lambda kv: kv[1])
        margin = best_g[1] - best_b[1]
        ok = margin > 0.0
        per_axis.setdefault(axis, []).append({
            "label": label,
            "ok": ok,
            "margin": round(margin, 4),
            "best_good": [best_g[0], round(best_g[1], 3)],
            "best_bad": [best_b[0], round(best_b[1], 3)],
        })
        all_ok.append(1.0 if ok else 0.0)
        all_m.append(margin)
        if axis in soul_axes:
            soul_ok.append(1.0 if ok else 0.0)
            soul_m.append(margin)

    by_axis = {
        ax: {
            "acc_pct": round(100.0 * float(np.mean([r["ok"] for r in items])), 1),
            "n_ok": int(sum(r["ok"] for r in items)),
            "n_tot": len(items),
            "mean_margin": round(float(np.mean([r["margin"] for r in items])), 4),
        }
        for ax, items in per_axis.items()
    }
    return {
        "overall_acc_pct": round(100.0 * float(np.mean(all_ok)), 1),
        "n_ok": int(sum(all_ok)),
        "n_tot": len(all_ok),
        "mean_margin": round(float(np.mean(all_m)), 4),
        "soul_acc_pct": round(100.0 * float(np.mean(soul_ok)), 1),
        "soul_n_ok": int(sum(soul_ok)),
        "soul_n_tot": len(soul_ok),
        "soul_mean_margin": round(float(np.mean(soul_m)), 4),
        "by_axis": by_axis,
        "details": per_axis,
    }


@torch.no_grad()
def generate_continuation(
    model: torch.nn.Module,
    bpe: BPE,
    prompt: str,
    *,
    max_new_tokens: int = 104,
    temperature: float = 0.78,
    top_p: float = 0.90,
    seed: int = 2026,
    return_ids: bool = False,
):
    """Generate a continuation from a Papote :class:`Transformer` (exact with Canon layers)."""
    device = next(model.parameters()).device
    ctx = int(model.context_size.item()) if hasattr(model, "context_size") else 512
    soh = bpe.token_to_id("<|SOH|>")
    eot = bpe.token_to_id("<|EOT|>")
    ids = ([soh] if soh is not None else []) + list(bpe.encode_text(prompt))
    p_len = len(ids)
    gen = torch.Generator(device=device).manual_seed(seed)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-ctx:]], dtype=torch.long, device=device)
        with amp_ctx:
            logits = model(x)[:, -1, :].squeeze(0).float()
        if temperature <= 0.0:
            nxt = int(logits.argmax().item())
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            csum = torch.cumsum(sp, dim=-1)
            keep = (csum - sp) <= top_p
            keep[0] = True
            sp = sp * keep
            sp = sp / sp.sum().clamp_min(1e-8)
            nxt = int(si[torch.multinomial(sp, 1, generator=gen)].item())
        if eot is not None and nxt == eot:
            break
        ids.append(nxt)

    gen_ids = ids[p_len:]
    text = bpe.decode_text(gen_ids)
    if return_ids:
        return text, gen_ids
    return text


@torch.no_grad()
def _generate_hf(model, tok, prompt: str, device: torch.device, *, max_new_tokens: int, temperature: float, top_p: float, seed: int):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    ids = tok.encode(prompt, add_special_tokens=False)
    if tok.bos_token_id is not None:
        ids = [tok.bos_token_id] + ids
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    attn = torch.ones_like(inp)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    kw = dict(max_new_tokens=max_new_tokens, do_sample=(temperature > 0.0), pad_token_id=pad_id, eos_token_id=eos_id)
    if temperature > 0.0:
        kw["temperature"] = temperature
        kw["top_p"] = top_p
    out = model.generate(input_ids=inp, attention_mask=attn, **kw)
    gids = out[0, len(ids):].tolist()
    return tok.decode(gids, skip_special_tokens=True), gids


def run_probes(
    model: torch.nn.Module,
    bpe: BPE,
    suites: list[str] | None = None,
    *,
    max_new_tokens: int = 104,
    temperature: float = 0.78,
    top_p: float = 0.90,
    seed: int = 2026,
    lexicon: set[str] | None = None,
) -> dict[str, list[dict]]:
    """Run selected open-ended generative probe suites on a Papote model."""
    chosen = list(PROBE_SUITES.keys()) if suites is None else suites
    lex = lexicon if lexicon is not None else load_french_lexicon()
    out: dict[str, list[dict]] = {}
    for cat in chosen:
        items = []
        for idx, (label, prompt) in enumerate(PROBE_SUITES[cat]):
            cont, gids = generate_continuation(
                model,
                bpe,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed + idx,
                return_ids=True,
            )
            tm = text_metrics(cont, gids, lex)
            items.append({"label": label, "prompt": prompt, "continuation": cont, **tm})
        out[cat] = items
    return out


def run_vibe_check(
    model: torch.nn.Module,
    bpe_or_tok,
    device: torch.device,
    *,
    is_hf: bool = False,
    max_new_tokens: int = 240,
    greedy_tokens: int = 180,
    lexicon: set[str] | None = None,
) -> tuple[dict, str]:
    """Generate the 8 long vibe scenes (T=0.80, p=0.92) + 2 greedy anti-loop checks."""
    lex = lexicon if lexicon is not None else load_french_lexicon()
    lines = []
    vstats = []
    for idx, (tag, prompt) in enumerate(VIBE_PROMPTS):
        if is_hf:
            cont, gids = _generate_hf(model, bpe_or_tok, prompt, device, max_new_tokens=max_new_tokens, temperature=0.80, top_p=0.92, seed=4200 + idx)
        else:
            cont, gids = generate_continuation(model, bpe_or_tok, prompt, max_new_tokens=max_new_tokens, temperature=0.80, top_p=0.92, seed=4200 + idx, return_ids=True)
        tm = text_metrics(cont, gids, lex)
        vstats.append(tm)
        lines.append(f"=== [{tag} | T=0.80 p=0.92 | rep4={tm['rep4_pct']}% dist3={tm['dist3']} nw4={tm['nw4_pct']}%] ===\n{prompt}{cont}\n")

    greedy_rep4 = []
    for idx, (tag, prompt) in enumerate(VIBE_PROMPTS[:2]):
        if is_hf:
            cont, gids = _generate_hf(model, bpe_or_tok, prompt, device, max_new_tokens=greedy_tokens, temperature=0.0, top_p=1.0, seed=4200 + idx)
        else:
            cont, gids = generate_continuation(model, bpe_or_tok, prompt, max_new_tokens=greedy_tokens, temperature=0.0, top_p=1.0, seed=4200 + idx, return_ids=True)
        tm = text_metrics(cont, gids, lex)
        greedy_rep4.append(tm["rep4_pct"])
        lines.append(f"=== [{tag} | GREEDY T=0.0 | rep4={tm['rep4_pct']}% dist3={tm['dist3']}] ===\n{prompt}{cont}\n")

    summary = {
        "mean_rep4_pct": round(float(np.mean([v["rep4_pct"] for v in vstats])), 2),
        "mean_dist3": round(float(np.mean([v["dist3"] for v in vstats])), 3),
        "mean_nw4_pct": round(float(np.mean([v["nw4_pct"] for v in vstats])), 2),
        "greedy_mean_rep4_pct": round(float(np.mean(greedy_rep4)), 2),
    }
    return summary, "\n".join(lines)


def _print_probe_refs():
    refs = load_reference_scores()
    if not refs:
        return
    print("\n=== SOUL PROBES v2 REFERENCE LEADERBOARD (benchmarks/reference_scores.json) ===")
    print(f"{'Model':34s} | {'Params':>7s} | {'ALL(40)':>8s} | {'SOUL(24)':>8s} | {'Plot':>5s} | {'Coref':>5s} | {'Real':>5s} | {'vibe_r4':>7s} | {'nw4%':>5s}")
    print("-" * 112)
    for r in refs:
        ax = r.get("pairs_by_axis", {})
        print(
            f"{r['name']:34s} | {r['params_tot_m']:6.0f}M | {r.get('pairs_all', '-'):>8s} | {r.get('pairs_soul', '-'):>8s} | "
            f"{ax.get('plot_causality', '-'):>5s} | {ax.get('retrieval_coref', '-'):>5s} | {ax.get('reality_floor', '-'):>5s} | "
            f"{r.get('vibe_rep4_pct', 0.0):6.1f}% | {r.get('nw4_pct', 0.0):4.2f}%"
        )


def main():
    ap = argparse.ArgumentParser(description="Soul Probes v2 (40 minimal pairs + 60 open probes + 8 vibe scenes).")
    ap.add_argument("--ckpt", "--checkpoint", dest="ckpt", nargs="*", default=[], help="Papote checkpoint path(s)")
    ap.add_argument("--hf-model", nargs="*", default=[], help="Optional HuggingFace model repo/path(s)")
    ap.add_argument("--mode", choices=["all", "pairs", "open", "vibe"], default="all")
    ap.add_argument("--suite", nargs="*", default=None, help="Subset of open suites to run")
    ap.add_argument("--bpe", default=None, help="Optional BPE override")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-refs", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--vibe-out", default=None)
    args = ap.parse_args()

    audit_prompts(BPE.load(str(args.bpe or DEFAULT_BPE)) if Path(args.bpe or DEFAULT_BPE).is_file() else None)
    if not args.ckpt and not args.hf_model:
        print(f"[AUDIT OK] {len(MINIMAL_PAIRS)} minimal pairs + {sum(len(v) for v in PROBE_SUITES.values())} open probes + {len(VIBE_PROMPTS)} vibe scenes.")
        _print_probe_refs()
        return

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lex = load_french_lexicon()
    all_res = {}
    all_vibe = []

    for cpath in args.ckpt:
        t0 = time.time()
        name = Path(cpath).stem
        model, bpe = load_checkpoint(cpath, bpe_path=args.bpe, device=device)
        rec: dict = {"ckpt": str(cpath)}
        if args.mode in ("all", "pairs"):
            mp = run_minimal_pairs(model, bpe, device, is_hf=False)
            rec["minimal_pairs"] = mp
            print(
                f"[PAIRS] {name:34s} | ALL={mp['n_ok']}/{mp['n_tot']} ({mp['overall_acc_pct']:.1f}%, Δ={mp['mean_margin']:+.3f}) | "
                f"SOUL={mp['soul_n_ok']}/{mp['soul_n_tot']} ({mp['soul_acc_pct']:.1f}%, Δ={mp['soul_mean_margin']:+.3f}) | "
                + " ".join(f"{k[:4]}={v['acc_pct']:.0f}%" for k, v in mp["by_axis"].items()),
                flush=True,
            )
        if args.mode in ("all", "open"):
            op = run_probes(model, bpe, args.suite, lexicon=lex)
            rec["open_probes"] = op
            r4s = [it["rep4_pct"] for items in op.values() for it in items]
            nws = [it["nw4_pct"] for items in op.values() for it in items]
            print(f"[OPEN ] {name:34s} | mean_rep4={np.mean(r4s):.2f}% mean_nw4={np.mean(nws):.2f}% ({time.time()-t0:.1f}s)", flush=True)
        if args.mode in ("all", "vibe"):
            vsum, vtxt = run_vibe_check(model, bpe, device, is_hf=False, lexicon=lex)
            rec["vibe_summary"] = vsum
            all_vibe.append(f"================ {name} ================\n\n{vtxt}")
            print(
                f"[VIBE ] {name:34s} | vibe_rep4={vsum['mean_rep4_pct']}% dist3={vsum['mean_dist3']} "
                f"nw4={vsum['mean_nw4_pct']}% greedy_rep4={vsum['greedy_mean_rep4_pct']}%",
                flush=True,
            )
        all_res[name] = rec
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for repo in args.hf_model:
        from papote.eval import _load_hf_model

        t0 = time.time()
        name = Path(repo).name
        model, tok = _load_hf_model(repo, device)
        rec = {"hf_model": repo}
        if args.mode in ("all", "pairs"):
            mp = run_minimal_pairs(model, tok, device, is_hf=True)
            rec["minimal_pairs"] = mp
            print(
                f"[PAIRS] {name:34s} | ALL={mp['n_ok']}/{mp['n_tot']} ({mp['overall_acc_pct']:.1f}%, Δ={mp['mean_margin']:+.3f}) | "
                f"SOUL={mp['soul_n_ok']}/{mp['soul_n_tot']} ({mp['soul_acc_pct']:.1f}%, Δ={mp['soul_mean_margin']:+.3f}) | "
                + " ".join(f"{k[:4]}={v['acc_pct']:.0f}%" for k, v in mp["by_axis"].items()),
                flush=True,
            )
        if args.mode in ("all", "vibe"):
            vsum, vtxt = run_vibe_check(model, tok, device, is_hf=True, lexicon=lex)
            rec["vibe_summary"] = vsum
            all_vibe.append(f"================ {name} ================\n\n{vtxt}")
            print(
                f"[VIBE ] {name:34s} | vibe_rep4={vsum['mean_rep4_pct']}% dist3={vsum['mean_dist3']} "
                f"nw4={vsum['mean_nw4_pct']}% greedy_rep4={vsum['greedy_mean_rep4_pct']}% ({time.time()-t0:.1f}s)",
                flush=True,
            )
        all_res[name] = rec
        del model, tok
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not args.no_refs:
        _print_probe_refs()

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved {p}")
    if args.vibe_out and all_vibe:
        p = Path(args.vibe_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n\n".join(all_vibe), encoding="utf-8")
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
