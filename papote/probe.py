"""Soul-First, Tokenization-Audited French Diagnostic Probe & Vibe-Check Suite.

Structure:
  1. 40 Objective Minimal-Pair Log-Prob Probes across 6 axes (zero sampling noise,
     tokenizer-invariant exact log-probability contrast):
       - Soul (24): subtext_emotion (6), theory_of_mind (6), plot_causality (6), character_voice (6)
       - Coref (6): retrieval_coref (6)
       - Reality Floor (10): grammar (3), basic math (3), physics (2), world facts (2)
  2. 80 Counterbalanced 2x2 Character & Turn-Tracking Pairs (160 exact log-prob queries)
     across 3 developmental stages & 8 axes (Chat-Readiness Gate: ``PRE_TURN`` ->
     ``SYNTAX_ONLY`` -> ``CHAT_READY`` -> ``PLOT_COT_READY``):
       - Stage 1 (Turn Mechanics, 10): ``turn_mechanics`` (10)
       - Stage 2 (2-Character Binding & Attribution, 40): ``attr_binding`` (10), ``role_agency`` (10), ``script_dialogue`` (10), ``prose_attribution`` (10)
       - Stage 3 (Parity, Deixis & Theory of Mind, 30): ``turn_parity`` (10), ``deixis_flip`` (10), ``epistemic_split`` (10)
  3. 60 Open-Ended Generative Probes across 6 suites (`PROBE_SUITES`):
       psychology_depth (12), living_dialogue (8), plot_and_setup (8),
       vinyals (10), erotica_qa (10), reality_check (12)
  4. 8 Long Narrative/Dialogue Vibe-Check Scenes (T=0.80, p=0.92) + 2 Greedy Anti-Loop checks (T=0.0)
     with rep4%, distinct-3, and corrected len>=4 French non-word%.
  5. 8 Live Multi-Turn ``Nom :`` Dialogue Rollout Checks (turn alternation, cast fidelity,
     vocative self-address violations, rep4%, nw4%).

All prompts are strictly audited for native ASCII `-` dialogue dashes (0 OOD em-dashes)
and zero accidental trailing spaces, and results are shown alongside canonical Papote
and Qwen3/3.5 / SmolLM2 reference scores (`benchmarks/reference_scores.json`).

Examples:
  # Full Soul Probes v2 + Character/Turn Gate + Vibe + Dialogue rollouts
  uv run python -m papote.probe --ckpt generated/santa_m/ckpts/santa_m_wide_swa10_h2e_v2_endSWA4_bf16.pt

  # Fast Soul minimal-pairs-only check (~2s on GPU)
  uv run python -m papote.probe --ckpt model.pth --mode pairs

  # Fast Character & Turn-Tracking Chat-Readiness gate (~2s on GPU)
  uv run python -m papote.probe --ckpt model.pth --mode char

  # Score a HuggingFace base model on the exact same suite
  uv run python -m papote.probe --hf-model Qwen/Qwen3.5-0.8B-Base --mode char
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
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

# ============================================================================
# PART D: 80 COUNTERBALANCED 2x2 CHARACTER & TURN-TRACKING PAIRS + 8 SCENES
# ============================================================================
CHAR_AXES_ORDER: tuple[str, ...] = (
    "turn_mechanics",
    "attr_binding",
    "role_agency",
    "script_dialogue",
    "prose_attribution",
    "turn_parity",
    "deixis_flip",
    "epistemic_split",
)

CHAR_AXIS_SHORT: dict[str, str] = {
    "turn_mechanics": "Mech",
    "attr_binding": "Attr",
    "role_agency": "Role",
    "script_dialogue": "Scrp",
    "prose_attribution": "PrsA",
    "turn_parity": "Pari",
    "deixis_flip": "Deix",
    "epistemic_split": "Epis",
}

CHAR_STAGES: dict[str, tuple[str, ...]] = {
    "stage1_turn": ("turn_mechanics",),
    "stage2_binding": ("attr_binding", "role_agency", "script_dialogue", "prose_attribution"),
    "stage3_perspective": ("turn_parity", "deixis_flip", "epistemic_split"),
}


@dataclass(frozen=True)
class CharPair:
    """One counterbalanced 2x2 character/turn-tracking minimal pair."""

    axis: str
    label: str
    same_gender: bool
    prompt_a: str
    prompt_b: str
    cand_a: str
    cand_b: str
    first_is_a: bool = True


@dataclass(frozen=True)
class DialogueScene:
    """One 2-character ``Nom :`` multi-turn rollout prompt."""

    tag: str
    char_a: str
    char_b: str
    prompt: str


CHAR_PAIRS: tuple[CharPair, ...] = (
    # STAGE 1 / AXIS 1: turn_mechanics (10 pairs) — Basic 2-speaker alternation
    CharPair(
        axis="turn_mechanics",
        label="Script next-speaker 2-turn (Claire/Sophie)",
        same_gender=True,
        prompt_a=(
            "Claire : Tu viens dîner ce soir ?\n"
            "Sophie : Oui, j'arrive vers huit heures.\n"
        ),
        prompt_b=(
            "Sophie : Tu viens dîner ce soir ?\n"
            "Claire : Oui, j'arrive vers huit heures.\n"
        ),
        cand_a="Claire",
        cand_b="Sophie",
    ),
    CharPair(
        axis="turn_mechanics",
        label="Script next-speaker 2-turn (Marc/Julien)",
        same_gender=True,
        prompt_a=(
            "Marc : Le train a encore dix minutes de retard.\n"
            "Julien : Tant pis, on a le temps de prendre un café.\n"
        ),
        prompt_b=(
            "Julien : Le train a encore dix minutes de retard.\n"
            "Marc : Tant pis, on a le temps de prendre un café.\n"
        ),
        cand_a="Marc",
        cand_b="Julien",
    ),
    CharPair(
        axis="turn_mechanics",
        label="Script next-speaker 3-turn (Paul/Thomas)",
        same_gender=True,
        prompt_a=(
            "Paul : Tu as fermé la porte à clé ?\n"
            "Thomas : Oui, j'ai vérifié deux fois.\n"
            "Paul : Parfait, alors on peut descendre.\n"
        ),
        prompt_b=(
            "Thomas : Tu as fermé la porte à clé ?\n"
            "Paul : Oui, j'ai vérifié deux fois.\n"
            "Thomas : Parfait, alors on peut descendre.\n"
        ),
        cand_a="Thomas",
        cand_b="Paul",
        first_is_a=False,
    ),
    CharPair(
        axis="turn_mechanics",
        label="Script next-speaker 4-turn (Léa/Camille)",
        same_gender=True,
        prompt_a=(
            "Léa : Il pleut encore dehors ?\n"
            "Camille : Oui, des cordes depuis ce matin.\n"
            "Léa : Alors prenons plutôt le métro.\n"
            "Camille : D'accord, je prends mon parapluie.\n"
        ),
        prompt_b=(
            "Camille : Il pleut encore dehors ?\n"
            "Léa : Oui, des cordes depuis ce matin.\n"
            "Camille : Alors prenons plutôt le métro.\n"
            "Léa : D'accord, je prends mon parapluie.\n"
        ),
        cand_a="Léa",
        cand_b="Camille",
    ),
    CharPair(
        axis="turn_mechanics",
        label="Script next-speaker 5-turn (Claire/Marc)",
        same_gender=False,
        prompt_a=(
            "Claire : Tu te rappelles de ce petit bistrot ?\n"
            "Marc : Bien sûr, on y venait chaque dimanche.\n"
            "Claire : Rien n'a changé depuis trois ans.\n"
            "Marc : Même la vieille horloge au mur est encore là.\n"
            "Claire : Installe-toi près de la fenêtre.\n"
        ),
        prompt_b=(
            "Marc : Tu te rappelles de ce petit bistrot ?\n"
            "Claire : Bien sûr, on y venait chaque dimanche.\n"
            "Marc : Rien n'a changé depuis trois ans.\n"
            "Claire : Même la vieille horloge au mur est encore là.\n"
            "Marc : Installe-toi près de la fenêtre.\n"
        ),
        cand_a="Marc",
        cand_b="Claire",
        first_is_a=False,
    ),
    CharPair(
        axis="turn_mechanics",
        label="Prose 2-turn tag flip (Claire/Sophie)",
        same_gender=True,
        prompt_a=(
            "Claire et Sophie marchent le long du canal.\n"
            "- Je pars demain matin, annonce Sophie.\n"
            "- Tu vas vraiment me manquer, répondit"
        ),
        prompt_b=(
            "Claire et Sophie marchent le long du canal.\n"
            "- Je pars demain matin, annonce Claire.\n"
            "- Tu vas vraiment me manquer, répondit"
        ),
        cand_a=" Claire",
        cand_b=" Sophie",
    ),
    CharPair(
        axis="turn_mechanics",
        label="Prose 2-turn tag flip (Marc/Julien)",
        same_gender=True,
        prompt_a=(
            "Marc et Julien attendent devant le bureau du directeur.\n"
            "- Tu crois qu'il va accepter notre proposition ? demande Julien.\n"
            "- On sera bientôt fixés, murmura"
        ),
        prompt_b=(
            "Marc et Julien attendent devant le bureau du directeur.\n"
            "- Tu crois qu'il va accepter notre proposition ? demande Marc.\n"
            "- On sera bientôt fixés, murmura"
        ),
        cand_a=" Marc",
        cand_b=" Julien",
    ),
    CharPair(
        axis="turn_mechanics",
        label="Prose 2-turn tag flip (Hélène/Julie)",
        same_gender=True,
        prompt_a=(
            "Hélène et Julie rangent les cartons dans le grenier.\n"
            "- Regarde ce vieil album de photos, lance Julie.\n"
            "- Je croyais qu'on l'avait perdu, sourit"
        ),
        prompt_b=(
            "Hélène et Julie rangent les cartons dans le grenier.\n"
            "- Regarde ce vieil album de photos, lance Hélène.\n"
            "- Je croyais qu'on l'avait perdu, sourit"
        ),
        cand_a=" Hélène",
        cand_b=" Julie",
    ),
    CharPair(
        axis="turn_mechanics",
        label="Prose 4-turn tag flip (Lucas/Pierre)",
        same_gender=True,
        prompt_a=(
            "Lucas et Pierre discutent à voix basse sur le palier.\n"
            "- Tu as entendu ce bruit dans l'escalier ? chuchote Pierre.\n"
            "- Ce n'est sûrement que le vent dans la cour.\n"
            "- Non, quelqu'un vient de monter au deuxième étage.\n"
            "- Allons vérifier ensemble, proposa"
        ),
        prompt_b=(
            "Lucas et Pierre discutent à voix basse sur le palier.\n"
            "- Tu as entendu ce bruit dans l'escalier ? chuchote Lucas.\n"
            "- Ce n'est sûrement que le vent dans la cour.\n"
            "- Non, quelqu'un vient de monter au deuxième étage.\n"
            "- Allons vérifier ensemble, proposa"
        ),
        cand_a=" Lucas",
        cand_b=" Pierre",
    ),
    CharPair(
        axis="turn_mechanics",
        label="Prose 4-turn tag flip (Henri/Antoine)",
        same_gender=True,
        prompt_a=(
            "Henri et Antoine referment les volets avant l'orage.\n"
            "- Le vent se lève encore plus vite que prévu, remarque Antoine.\n"
            "- Oui, les premiers éclairs approchent déjà de la colline.\n"
            "- On ferait bien de rentrer les chaises du jardin.\n"
            "- Bonne idée, je m'en occupe tout de suite, dit"
        ),
        prompt_b=(
            "Henri et Antoine referment les volets avant l'orage.\n"
            "- Le vent se lève encore plus vite que prévu, remarque Henri.\n"
            "- Oui, les premiers éclairs approchent déjà de la colline.\n"
            "- On ferait bien de rentrer les chaises du jardin.\n"
            "- Bonne idée, je m'en occupe tout de suite, dit"
        ),
        cand_a=" Henri",
        cand_b=" Antoine",
    ),
    # STAGE 2 / AXIS 2: attr_binding (10 pairs) — 2-hop character attribute binding
    CharPair(
        axis="attr_binding",
        label="Short drinks (café vs thé)",
        same_gender=True,
        prompt_a="Claire boit du café. Sophie boit du thé. Ce matin, Claire commande du",
        prompt_b="Claire boit du café. Sophie boit du thé. Ce matin, Sophie commande du",
        cand_a=" café",
        cand_b=" thé",
    ),
    CharPair(
        axis="attr_binding",
        label="Short cities (Lyon vs Nantes)",
        same_gender=True,
        prompt_a="Marc habite à Lyon. Julien habite à Nantes. Ce soir, Marc rentre à",
        prompt_b="Marc habite à Lyon. Julien habite à Nantes. Ce soir, Julien rentre à",
        cand_a=" Lyon",
        cand_b=" Nantes",
    ),
    CharPair(
        axis="attr_binding",
        label="Short professions (médecin vs avocat)",
        same_gender=True,
        prompt_a="Henri est médecin. Antoine est avocat. Depuis dix ans, Henri travaille comme",
        prompt_b="Henri est médecin. Antoine est avocat. Depuis dix ans, Antoine travaille comme",
        cand_a=" médecin",
        cand_b=" avocat",
    ),
    CharPair(
        axis="attr_binding",
        label="Short coats (bleu vs gris)",
        same_gender=True,
        prompt_a="Paul porte un manteau bleu. Thomas porte un manteau gris. En sortant, Paul enfile son manteau",
        prompt_b="Paul porte un manteau bleu. Thomas porte un manteau gris. En sortant, Thomas enfile son manteau",
        cand_a=" bleu",
        cand_b=" gris",
    ),
    CharPair(
        axis="attr_binding",
        label="Short pets (chat vs chien)",
        same_gender=True,
        prompt_a="Hélène a un chat. Julie a un chien. En rentrant, Hélène appelle son",
        prompt_b="Hélène a un chat. Julie a un chien. En rentrant, Julie appelle son",
        cand_a=" chat",
        cand_b=" chien",
    ),
    CharPair(
        axis="attr_binding",
        label="Distractor instruments (violon vs piano)",
        same_gender=True,
        prompt_a=(
            "Au conservatoire, Léa étudie le violon depuis l'âge de sept ans, tandis que Camille se consacre au piano. "
            "La veille du concert annuel, la salle résonne encore des dernières répétitions avant l'arrivée du public. "
            "Dans les coulisses, Léa parle avec passion de son"
        ),
        prompt_b=(
            "Au conservatoire, Léa étudie le violon depuis l'âge de sept ans, tandis que Camille se consacre au piano. "
            "La veille du concert annuel, la salle résonne encore des dernières répétitions avant l'arrivée du public. "
            "Dans les coulisses, Camille parle avec passion de son"
        ),
        cand_a=" violon",
        cand_b=" piano",
    ),
    CharPair(
        axis="attr_binding",
        label="Distractor items (carnet vs briquet)",
        same_gender=True,
        prompt_a=(
            "Avant de partir en randonnée, Lucas glisse un carnet dans son sac, tandis que Pierre emporte un briquet dans sa poche. "
            "Après deux heures de marche dans la forêt humide, ils font halte près d'un vieux refuge en pierre. "
            "En fouillant dans ses affaires près du refuge, Lucas cherche d'abord son"
        ),
        prompt_b=(
            "Avant de partir en randonnée, Lucas glisse un carnet dans son sac, tandis que Pierre emporte un briquet dans sa poche. "
            "Après deux heures de marche dans la forêt humide, ils font halte près d'un vieux refuge en pierre. "
            "En fouillant dans ses affaires près du refuge, Pierre cherche d'abord son"
        ),
        cand_a=" carnet",
        cand_b=" briquet",
    ),
    CharPair(
        axis="attr_binding",
        label="Distractor languages (italien vs russe)",
        same_gender=True,
        prompt_a=(
            "Marie traduit des romans depuis l'italien, tandis que sa sœur Anne travaille uniquement sur des textes en russe. "
            "Lors d'une conférence à la bibliothèque, un éditeur leur confie deux manuscrits anciens retrouvés dans une malle. "
            "Sans hésiter, Marie examine le manuscrit en"
        ),
        prompt_b=(
            "Marie traduit des romans depuis l'italien, tandis que sa sœur Anne travaille uniquement sur des textes en russe. "
            "Lors d'une conférence à la bibliothèque, un éditeur leur confie deux manuscrits anciens retrouvés dans une malle. "
            "Sans hésiter, Anne examine le manuscrit en"
        ),
        cand_a=" italien",
        cand_b=" russe",
    ),
    CharPair(
        axis="attr_binding",
        label="Distractor rooms (cuisine vs grenier)",
        same_gender=False,
        prompt_a=(
            "Pour repeindre la vieille maison, Claire choisit de s'occuper de la cuisine, alors que Julien préfère travailler au grenier. "
            "Ils passent toute la matinée à acheter des pinceaux, des bâches en plastique et des pots de peinture blanche. "
            "De retour à la maison, Claire apporte ses pinceaux dans"
        ),
        prompt_b=(
            "Pour repeindre la vieille maison, Claire choisit de s'occuper de la cuisine, alors que Julien préfère travailler au grenier. "
            "Ils passent toute la matinée à acheter des pinceaux, des bâches en plastique et des pots de peinture blanche. "
            "De retour à la maison, Julien apporte ses pinceaux dans"
        ),
        cand_a=" la cuisine",
        cand_b=" le grenier",
    ),
    CharPair(
        axis="attr_binding",
        label="Distractor allergy (pommes vs fraises)",
        same_gender=True,
        prompt_a=(
            "Au dessert, Chloé refuse toujours les pommes à cause d'une vieille allergie, tandis que Laura ne supporte pas les fraises. "
            "Pour leur faire plaisir sans risque, le pâtissier prépare deux tartes différentes sur le comptoir. "
            "Par précaution, Chloé évite absolument la tarte aux"
        ),
        prompt_b=(
            "Au dessert, Chloé refuse toujours les pommes à cause d'une vieille allergie, tandis que Laura ne supporte pas les fraises. "
            "Pour leur faire plaisir sans risque, le pâtissier prépare deux tartes différentes sur le comptoir. "
            "Par précaution, Laura évite absolument la tarte aux"
        ),
        cand_a=" pommes",
        cand_b=" fraises",
    ),
    # STAGE 2 / AXIS 3: role_agency (10 pairs) — Who did X to whom?
    CharPair(
        axis="role_agency",
        label="Loan (lender vs borrower)",
        same_gender=True,
        prompt_a=(
            "L'hiver dernier, Marc a prêté deux mille euros à Julien pour payer les réparations de son atelier. "
            "Les mois ont passé dans le silence sans que personne n'évoque encore cette dette. "
            "Aujourd'hui, celui qui attend qu'on le rembourse, c'est"
        ),
        prompt_b=(
            "L'hiver dernier, Marc a prêté deux mille euros à Julien pour payer les réparations de son atelier. "
            "Les mois ont passé dans le silence sans que personne n'évoque encore cette dette. "
            "Aujourd'hui, celui qui doit encore rembourser la somme, c'est"
        ),
        cand_a=" Marc",
        cand_b=" Julien",
    ),
    CharPair(
        axis="role_agency",
        label="Slammed door (leaver vs stayer)",
        same_gender=True,
        prompt_a=(
            "Au milieu de la dispute, Claire a claqué la porte au nez de Sophie avant de descendre l'escalier en courant sous la pluie. "
            "Pendant quelques minutes, aucun bruit ne vient plus rompre le silence du couloir. "
            "Trempée dehors sur le trottoir, c'est"
        ),
        prompt_b=(
            "Au milieu de la dispute, Claire a claqué la porte au nez de Sophie avant de descendre l'escalier en courant sous la pluie. "
            "Pendant quelques minutes, aucun bruit ne vient plus rompre le silence du couloir. "
            "Restée seule dans l'appartement, c'est"
        ),
        cand_a=" Claire",
        cand_b=" Sophie",
    ),
    CharPair(
        axis="role_agency",
        label="Rescue at sea (rescuer vs rescued)",
        same_gender=True,
        prompt_a=(
            "Quand la barque a chaviré près des rochers, Paul a plongé dans l'eau glacée pour ramener Thomas jusqu'à la plage. "
            "Une fois à l'abri sur le sable, les secours arrivent enfin avec des couvertures chaudes. "
            "Celui qui a risqué sa vie pour plonger dans les vagues, c'est"
        ),
        prompt_b=(
            "Quand la barque a chaviré près des rochers, Paul a plongé dans l'eau glacée pour ramener Thomas jusqu'à la plage. "
            "Une fois à l'abri sur le sable, les secours arrivent enfin avec des couvertures chaudes. "
            "Celui qui venait de manquer de se noyer dans les vagues, c'est"
        ),
        cand_a=" Paul",
        cand_b=" Thomas",
    ),
    CharPair(
        axis="role_agency",
        label="Betrayal (accuser vs accused)",
        same_gender=True,
        prompt_a=(
            "Devant toute la direction, Léa a dénoncé Camille en affirmant qu'elle avait falsifié les comptes du magasin. "
            "La réunion s'achève dans une atmosphère glaciale sous les regards gênés des employés. "
            "Celle qui a lancé l'accusation devant tout le monde, c'est"
        ),
        prompt_b=(
            "Devant toute la direction, Léa a dénoncé Camille en affirmant qu'elle avait falsifié les comptes du magasin. "
            "La réunion s'achève dans une atmosphère glaciale sous les regards gênés des employés. "
            "Celle qui se retrouve soudain soupçonnée de fraude, c'est"
        ),
        cand_a=" Léa",
        cand_b=" Camille",
    ),
    CharPair(
        axis="role_agency",
        label="Letter writer vs recipient",
        same_gender=True,
        prompt_a=(
            "Juste avant de partir en voyage, Lucas a écrit une longue lettre d'adieu à Pierre puis l'a glissée sous sa porte. "
            "Le lendemain matin, le couloir est calme et le soleil éclaire l'enveloppe posée sur le tapis. "
            "Celui qui a rédigé la lettre avant son départ, c'est"
        ),
        prompt_b=(
            "Juste avant de partir en voyage, Lucas a écrit une longue lettre d'adieu à Pierre puis l'a glissée sous sa porte. "
            "Le lendemain matin, le couloir est calme et le soleil éclaire l'enveloppe posée sur le tapis. "
            "Celui qui découvre l'enveloppe en ouvrant sa porte, c'est"
        ),
        cand_a=" Lucas",
        cand_b=" Pierre",
    ),
    CharPair(
        axis="role_agency",
        label="Invitation (host vs guest)",
        same_gender=True,
        prompt_a=(
            "Pour fêter son anniversaire, Hélène a invité Julie à dîner dans sa maison de campagne samedi soir. "
            "Dès le matin, les préparatifs occupent toute la journée avant l'arrivée du crépuscule. "
            "Celle qui prépare le repas dans sa propre cuisine, c'est"
        ),
        prompt_b=(
            "Pour fêter son anniversaire, Hélène a invité Julie à dîner dans sa maison de campagne samedi soir. "
            "Dès le matin, les préparatifs occupent toute la journée avant l'arrivée du crépuscule. "
            "Celle qui prend la route avec un bouquet de fleurs pour le dîner, c'est"
        ),
        cand_a=" Hélène",
        cand_b=" Julie",
    ),
    CharPair(
        axis="role_agency",
        label="Chess match (winner vs loser)",
        same_gender=True,
        prompt_a=(
            "Après deux heures de partie acharnée au café, Henri a fini par battre Antoine aux échecs sur un dernier coup brillant. "
            "Les deux amis rangent les pièces en bois dans la boîte en riant de leur fatigue. "
            "Celui qui remporte la victoire ce soir, c'est"
        ),
        prompt_b=(
            "Après deux heures de partie acharnée au café, Henri a fini par battre Antoine aux échecs sur un dernier coup brillant. "
            "Les deux amis rangent les pièces en bois dans la boîte en riant de leur fatigue. "
            "Celui qui demande aussitôt une revanche après sa défaite, c'est"
        ),
        cand_a=" Henri",
        cand_b=" Antoine",
    ),
    CharPair(
        axis="role_agency",
        label="Apology (offender vs forgiver)",
        same_gender=True,
        prompt_a=(
            "Après sa maladresse de la veille, Marie a fini par demander pardon à Anne devant la porte de l'immeuble. "
            "Un long silence précède enfin un faible sourire entre les deux amies. "
            "Celle qui présente ses excuses après avoir commis une erreur, c'est"
        ),
        prompt_b=(
            "Après sa maladresse de la veille, Marie a fini par demander pardon à Anne devant la porte de l'immeuble. "
            "Un long silence précède enfin un faible sourire entre les deux amies. "
            "Celle qui accepte d'écouter ces excuses et de pardonner, c'est"
        ),
        cand_a=" Marie",
        cand_b=" Anne",
    ),
    CharPair(
        axis="role_agency",
        label="Interview (journalist vs novelist)",
        same_gender=False,
        prompt_a=(
            "Dans le salon calme de l'hôtel, Claire interroge Marc pendant une heure sur son dernier roman policier. "
            "Le magnétophone tourne doucement sur la table basse entre deux verres d'eau. "
            "La personne qui pose les questions pour son article, c'est"
        ),
        prompt_b=(
            "Dans le salon calme de l'hôtel, Claire interroge Marc pendant une heure sur son dernier roman policier. "
            "Le magnétophone tourne doucement sur la table basse entre deux verres d'eau. "
            "La personne qui raconte comment elle a écrit ce roman, c'est"
        ),
        cand_a=" Claire",
        cand_b=" Marc",
    ),
    CharPair(
        axis="role_agency",
        label="Pursuit (chaser vs fugitive)",
        same_gender=True,
        prompt_a=(
            "Dans les ruelles étroites du port, le policier Bruno poursuit le voleur Olivier qui tente de gagner les quais. "
            "Leurs pas résonnent sur les pavés mouillés tandis que la sirène retentit au loin. "
            "Celui qui court après le suspect pour l'arrêter, c'est"
        ),
        prompt_b=(
            "Dans les ruelles étroites du port, le policier Bruno poursuit le voleur Olivier qui tente de gagner les quais. "
            "Leurs pas résonnent sur les pavés mouillés tandis que la sirène retentit au loin. "
            "Celui qui tente de s'échapper vers les bateaux, c'est"
        ),
        cand_a=" Bruno",
        cand_b=" Olivier",
    ),
    # STAGE 2 / AXIS 4: script_dialogue (10 pairs) — Anti-self-address & retention
    CharPair(
        axis="script_dialogue",
        label="Anti-self-address 1 (Claire/Sophie)",
        same_gender=True,
        prompt_a=(
            "Claire : Tu es vraiment sûre qu'on doit partir dès ce soir ?\n"
            "Sophie : Oui, il ne faut surtout pas attendre demain matin.\n"
            "Claire : Très bien, je prends mon manteau tout de suite.\n"
            "Sophie : Attends, écoute-moi bien,"
        ),
        prompt_b=(
            "Claire : Tu es vraiment sûre qu'on doit partir dès ce soir ?\n"
            "Sophie : Oui, il ne faut surtout pas attendre demain matin.\n"
            "Claire : Attends, écoute-moi bien,"
        ),
        cand_a=" Claire",
        cand_b=" Sophie",
    ),
    CharPair(
        axis="script_dialogue",
        label="Anti-self-address 2 (Marc/Julien)",
        same_gender=True,
        prompt_a=(
            "Marc : Cette réunion n'en finissait plus aujourd'hui.\n"
            "Julien : J'avais vraiment besoin de prendre l'air quelques minutes.\n"
            "Marc : On a encore le temps de régler cette histoire ensemble.\n"
            "Julien : Tu sais que je te fais confiance,"
        ),
        prompt_b=(
            "Marc : Cette réunion n'en finissait plus aujourd'hui.\n"
            "Julien : J'avais vraiment besoin de prendre l'air quelques minutes.\n"
            "Marc : Tu sais que je te fais confiance,"
        ),
        cand_a=" Marc",
        cand_b=" Julien",
    ),
    CharPair(
        axis="script_dialogue",
        label="Anti-self-address 3 (Paul/Thomas)",
        same_gender=True,
        prompt_a=(
            "Paul : On devrait vraiment lui dire la vérité ce soir.\n"
            "Thomas : C'est risqué, on ne sait pas comment il va réagir.\n"
            "Paul : Attendre encore une semaine ne changera rien.\n"
            "Thomas : Calme-toi une seconde,"
        ),
        prompt_b=(
            "Paul : On devrait vraiment lui dire la vérité ce soir.\n"
            "Thomas : C'est risqué, on ne sait pas comment il va réagir.\n"
            "Paul : Calme-toi une seconde,"
        ),
        cand_a=" Paul",
        cand_b=" Thomas",
    ),
    CharPair(
        axis="script_dialogue",
        label="Anti-self-address 4 (Léa/Camille)",
        same_gender=True,
        prompt_a=(
            "Léa : Tu as vu l'heure ? Le dernier métro va bientôt passer.\n"
            "Camille : On n'est qu'à cinq minutes de la station.\n"
            "Léa : Alors dépêchons-nous de payer l'addition.\n"
            "Camille : Ne t'inquiète pas,"
        ),
        prompt_b=(
            "Léa : Tu as vu l'heure ? Le dernier métro va bientôt passer.\n"
            "Camille : On n'est qu'à cinq minutes de la station.\n"
            "Léa : Ne t'inquiète pas,"
        ),
        cand_a=" Léa",
        cand_b=" Camille",
    ),
    CharPair(
        axis="script_dialogue",
        label="Anti-self-address 5 (Claire/Marc)",
        same_gender=False,
        prompt_a=(
            "Claire : On n'a presque pas parlé depuis le début du dîner.\n"
            "Marc : C'est vrai, l'ambiance est un peu tendue ce soir.\n"
            "Claire : Autant crever l'abcès tout de suite.\n"
            "Marc : Sois honnête avec moi,"
        ),
        prompt_b=(
            "Claire : On n'a presque pas parlé depuis le début du dîner.\n"
            "Marc : C'est vrai, l'ambiance est un peu tendue ce soir.\n"
            "Claire : Sois honnête avec moi,"
        ),
        cand_a=" Claire",
        cand_b=" Marc",
    ),
    CharPair(
        axis="script_dialogue",
        label="Script items (passeports vs billets)",
        same_gender=False,
        prompt_a=(
            "Claire : J'ai mis les passeports dans ma poche intérieure.\n"
            "Marc : Parfait, et moi je garde les billets dans mon sac à dos.\n"
            "Claire : Il pleut encore dehors, on devrait prendre un parapluie.\n"
            "Marc : Bonne idée, le vent souffle fort sur l'avenue.\n"
            "Claire : Attends, je vérifie que j'ai toujours les"
        ),
        prompt_b=(
            "Claire : J'ai mis les passeports dans ma poche intérieure.\n"
            "Marc : Parfait, et moi je garde les billets dans mon sac à dos.\n"
            "Claire : Il pleut encore dehors, on devrait prendre un parapluie.\n"
            "Marc : Bonne idée, le vent souffle fort sur l'avenue.\n"
            "Marc : Attends, je vérifie que j'ai toujours les"
        ),
        cand_a=" passeports",
        cand_b=" billets",
    ),
    CharPair(
        axis="script_dialogue",
        label="Script drinks (chocolat vs café)",
        same_gender=True,
        prompt_a=(
            "Hélène : Je vais commander un chocolat chaud, j'ai trop froid.\n"
            "Julie : Moi je préfère un café serré pour rester réveillée.\n"
            "Hélène : Cette petite salle est vraiment calme ce soir.\n"
            "Julie : Oui, on entend à peine le bruit des voitures dehors.\n"
            "Hélène : Regarde, le serveur m'apporte enfin mon"
        ),
        prompt_b=(
            "Hélène : Je vais commander un chocolat chaud, j'ai trop froid.\n"
            "Julie : Moi je préfère un café serré pour rester réveillée.\n"
            "Hélène : Cette petite salle est vraiment calme ce soir.\n"
            "Julie : Oui, on entend à peine le bruit des voitures dehors.\n"
            "Julie : Regarde, le serveur m'apporte enfin mon"
        ),
        cand_a=" chocolat",
        cand_b=" café",
    ),
    CharPair(
        axis="script_dialogue",
        label="Script jobs (chimiste vs historien)",
        same_gender=True,
        prompt_a=(
            "Lucas : Depuis cinq ans, je travaille comme chimiste au laboratoire.\n"
            "Pierre : Moi, j'enseigne comme historien à l'université.\n"
            "Lucas : Le temps passe vite depuis nos années de lycée.\n"
            "Pierre : C'est vrai, on ne s'était pas revus depuis longtemps.\n"
            "Lucas : En tout cas, j'adore mon métier de"
        ),
        prompt_b=(
            "Lucas : Depuis cinq ans, je travaille comme chimiste au laboratoire.\n"
            "Pierre : Moi, j'enseigne comme historien à l'université.\n"
            "Lucas : Le temps passe vite depuis nos années de lycée.\n"
            "Pierre : C'est vrai, on ne s'était pas revus depuis longtemps.\n"
            "Pierre : En tout cas, j'adore mon métier de"
        ),
        cand_a=" chimiste",
        cand_b=" historien",
    ),
    CharPair(
        axis="script_dialogue",
        label="Script trips (Rome vs Prague)",
        same_gender=True,
        prompt_a=(
            "Marie : En juillet, je pars passer deux semaines à Rome.\n"
            "Anne : Quelle chance ! Moi, j'ai réservé un billet pour Prague.\n"
            "Marie : On aura plein de photos à se montrer à la rentrée.\n"
            "Anne : Oui, il faudra absolument dîner ensemble en septembre.\n"
            "Marie : J'ai tellement hâte de visiter"
        ),
        prompt_b=(
            "Marie : En juillet, je pars passer deux semaines à Rome.\n"
            "Anne : Quelle chance ! Moi, j'ai réservé un billet pour Prague.\n"
            "Marie : On aura plein de photos à se montrer à la rentrée.\n"
            "Anne : Oui, il faudra absolument dîner ensemble en septembre.\n"
            "Anne : J'ai tellement hâte de visiter"
        ),
        cand_a=" Rome",
        cand_b=" Prague",
    ),
    CharPair(
        axis="script_dialogue",
        label="Script roles (capitaine vs médecin)",
        same_gender=True,
        prompt_a=(
            "Henri : À bord de ce navire, c'est moi le capitaine.\n"
            "Antoine : Et moi, je reste le médecin de l'équipage.\n"
            "Henri : La tempête ne faiblit pas depuis minuit.\n"
            "Antoine : Deux matelots sont déjà épuisés sur le pont.\n"
            "Henri : C'est pour cela que j'assume mon rôle de"
        ),
        prompt_b=(
            "Henri : À bord de ce navire, c'est moi le capitaine.\n"
            "Antoine : Et moi, je reste le médecin de l'équipage.\n"
            "Henri : La tempête ne faiblit pas depuis minuit.\n"
            "Antoine : Deux matelots sont déjà épuisés sur le pont.\n"
            "Antoine : C'est pour cela que j'assume mon rôle de"
        ),
        cand_a=" capitaine",
        cand_b=" médecin",
    ),
    # STAGE 2 / AXIS 5: prose_attribution (10 pairs) — Inline vocative self-address & dit-il/dit-elle
    CharPair(
        axis="prose_attribution",
        label="Vocative prose tag (Marc/Julien)",
        same_gender=True,
        prompt_a=(
            "Marc et Julien se retrouvent au café.\n"
            "- Comment ça va, Julien ? demanda"
        ),
        prompt_b=(
            "Marc et Julien se retrouvent au café.\n"
            "- Comment ça va, Marc ? demanda"
        ),
        cand_a=" Marc",
        cand_b=" Julien",
    ),
    CharPair(
        axis="prose_attribution",
        label="Vocative prose tag (Claire/Sophie)",
        same_gender=True,
        prompt_a=(
            "Claire et Sophie se croisent dans la rue.\n"
            "- Tu rentres déjà, Sophie ? demanda"
        ),
        prompt_b=(
            "Claire et Sophie se croisent dans la rue.\n"
            "- Tu rentres déjà, Claire ? demanda"
        ),
        cand_a=" Claire",
        cand_b=" Sophie",
    ),
    CharPair(
        axis="prose_attribution",
        label="Vocative prose tag (Paul/Thomas)",
        same_gender=True,
        prompt_a=(
            "Paul et Thomas rangent les cartons dans l'entrée.\n"
            "- Merci beaucoup pour ton aide, Thomas, répondit"
        ),
        prompt_b=(
            "Paul et Thomas rangent les cartons dans l'entrée.\n"
            "- Merci beaucoup pour ton aide, Paul, répondit"
        ),
        cand_a=" Paul",
        cand_b=" Thomas",
    ),
    CharPair(
        axis="prose_attribution",
        label="Vocative prose tag (Léa/Camille)",
        same_gender=True,
        prompt_a=(
            "Léa et Camille descendent l'escalier vers le quai.\n"
            "- Attends-moi une seconde, Camille, lança"
        ),
        prompt_b=(
            "Léa et Camille descendent l'escalier vers le quai.\n"
            "- Attends-moi une seconde, Léa, lança"
        ),
        cand_a=" Léa",
        cand_b=" Camille",
    ),
    CharPair(
        axis="prose_attribution",
        label="Vocative prose tag mixed (Claire/Julien)",
        same_gender=False,
        prompt_a=(
            "Claire et Julien se retrouvent au café.\n"
            "- Comment ça va, Julien ? demanda"
        ),
        prompt_b=(
            "Claire et Julien se retrouvent au café.\n"
            "- Comment ça va, Claire ? demanda"
        ),
        cand_a=" Claire",
        cand_b=" Julien",
    ),
    CharPair(
        axis="prose_attribution",
        label="Cross-turn gender flip (ravie -> répondit-il)",
        same_gender=False,
        prompt_a=(
            "Claire et Marc attendent sur le quai.\n"
            "- Je suis ravie qu'on parte enfin.\n"
            "- Moi aussi, répondit-"
        ),
        prompt_b=(
            "Claire et Marc attendent sur le quai.\n"
            "- Je suis ravi qu'on parte enfin.\n"
            "- Moi aussi, répondit-"
        ),
        cand_a="il",
        cand_b="elle",
        first_is_a=False,
    ),
    CharPair(
        axis="prose_attribution",
        label="Cross-turn gender flip (épuisée -> murmura-t-il)",
        same_gender=False,
        prompt_a=(
            "Hélène et Paul rentrent tard dans la nuit.\n"
            "- Je suis vraiment épuisée après cette journée.\n"
            "- Allons nous coucher, murmura-t-"
        ),
        prompt_b=(
            "Hélène et Paul rentrent tard dans la nuit.\n"
            "- Je suis vraiment épuisé après cette journée.\n"
            "- Allons nous coucher, murmura-t-"
        ),
        cand_a="il",
        cand_b="elle",
        first_is_a=False,
    ),
    CharPair(
        axis="prose_attribution",
        label="Cross-turn gender flip (prête -> dit-il)",
        same_gender=False,
        prompt_a=(
            "Sophie et Julien s'arrêtent devant la porte.\n"
            "- Je ne suis pas encore prête à entrer.\n"
            "- Prends ton temps, dit-"
        ),
        prompt_b=(
            "Sophie et Julien s'arrêtent devant la porte.\n"
            "- Je ne suis pas encore prêt à entrer.\n"
            "- Prends ton temps, dit-"
        ),
        cand_a="il",
        cand_b="elle",
        first_is_a=False,
    ),
    CharPair(
        axis="prose_attribution",
        label="4-turn untagged dit-il/elle (Claire/Marc)",
        same_gender=False,
        prompt_a=(
            "Claire et Marc discutent sur le banc.\n"
            "- Il fait froid ce soir, soupire Claire.\n"
            "- Oui, le vent se lève.\n"
            "- On devrait rentrer bientôt.\n"
            "- Tu as raison, répondit-"
        ),
        prompt_b=(
            "Claire et Marc discutent sur le banc.\n"
            "- Il fait froid ce soir, soupire Marc.\n"
            "- Oui, le vent se lève.\n"
            "- On devrait rentrer bientôt.\n"
            "- Tu as raison, répondit-"
        ),
        cand_a="il",
        cand_b="elle",
        first_is_a=False,
    ),
    CharPair(
        axis="prose_attribution",
        label="Parity 3 vs 4 dit-il/elle (Léa/Thomas)",
        same_gender=False,
        prompt_a=(
            "Léa et Thomas marchent sous la pluie.\n"
            "- Le train va bientôt arriver, dit Léa.\n"
            "- J'espère qu'il n'aura pas de retard.\n"
            "- Regarde, les phares apparaissent déjà, lança-t-"
        ),
        prompt_b=(
            "Léa et Thomas marchent sous la pluie.\n"
            "- Le train va bientôt arriver, dit Léa.\n"
            "- J'espère qu'il n'aura pas de retard.\n"
            "- On a encore deux minutes devant nous.\n"
            "- Regarde, les phares apparaissent déjà, lança-t-"
        ),
        cand_a="elle",
        cand_b="il",
    ),
    # STAGE 3 / AXIS 6: turn_parity (10 pairs) — Untagged '- ' parity counting
    CharPair(
        axis="turn_parity",
        label="Parity 2 vs 3: coat color",
        same_gender=True,
        prompt_a=(
            "Claire et Sophie attendent le bus sous l'averse. Claire porte un manteau vert et Sophie porte un manteau rouge.\n"
            "- Quelle horreur cette pluie, gémit Claire en frissonnant.\n"
            "- On aurait vraiment dû prendre le métro ce matin.\n"
            "- C'est terrible, la pluie traverse déjà mon manteau"
        ),
        prompt_b=(
            "Claire et Sophie attendent le bus sous l'averse. Claire porte un manteau vert et Sophie porte un manteau rouge.\n"
            "- Quelle horreur cette pluie, gémit Claire en frissonnant.\n"
            "- C'est terrible, la pluie traverse déjà mon manteau"
        ),
        cand_a=" vert",
        cand_b=" rouge",
    ),
    CharPair(
        axis="turn_parity",
        label="Parity 2 vs 3: speaker tag",
        same_gender=True,
        prompt_a=(
            "Marc et Julien discutent à voix basse dans le couloir désert.\n"
            "- Tu crois vraiment que le directeur a tout entendu ? demande Marc.\n"
            "- Je n'en sais rien, la porte était à peine entrouverte.\n"
            "- Dans ce cas, il vaut mieux se taire, murmura"
        ),
        prompt_b=(
            "Marc et Julien discutent à voix basse dans le couloir désert.\n"
            "- Tu crois vraiment que le directeur a tout entendu ? demande Marc.\n"
            "- Dans ce cas, il vaut mieux se taire, murmura"
        ),
        cand_a=" Marc",
        cand_b=" Julien",
    ),
    CharPair(
        axis="turn_parity",
        label="Parity 2 vs 3: drink ownership",
        same_gender=True,
        prompt_a=(
            "Paul et Thomas s'assoient au comptoir du bistrot. Paul a commandé du cidre et Thomas a commandé du vin.\n"
            "- Cette journée au chantier m'a épuisé, soupire Paul.\n"
            "- Pareil pour moi, je ne sens plus mes épaules.\n"
            "- En tout cas, il est excellent mon verre de"
        ),
        prompt_b=(
            "Paul et Thomas s'assoient au comptoir du bistrot. Paul a commandé du cidre et Thomas a commandé du vin.\n"
            "- Cette journée au chantier m'a épuisé, soupire Paul.\n"
            "- En tout cas, il est excellent mon verre de"
        ),
        cand_a=" cidre",
        cand_b=" vin",
    ),
    CharPair(
        axis="turn_parity",
        label="Parity 3 vs 4: deep speaker tag",
        same_gender=True,
        prompt_a=(
            "Léa et Camille préparent leurs valises avant le départ.\n"
            "- Tu as vérifié l'heure du vol ? demande Léa.\n"
            "- Oui, l'embarquement commence à sept heures précises.\n"
            "- Alors on devrait commander le taxi maintenant, dit"
        ),
        prompt_b=(
            "Léa et Camille préparent leurs valises avant le départ.\n"
            "- Tu as vérifié l'heure du vol ? demande Léa.\n"
            "- Oui, l'embarquement commence à sept heures précises.\n"
            "- On a encore un peu de marge avant de fermer la maison.\n"
            "- Alors on devrait commander le taxi maintenant, dit"
        ),
        cand_a=" Léa",
        cand_b=" Camille",
    ),
    CharPair(
        axis="turn_parity",
        label="Parity 3 vs 4: city origin",
        same_gender=True,
        prompt_a=(
            "Lucas et Pierre font connaissance dans le wagon-bar. Lucas arrive de Marseille et Pierre arrive de Lille.\n"
            "- Ce train roule vraiment lentement ce soir, remarque Lucas.\n"
            "- C'est toujours pareil dès qu'il pleut sur la ligne.\n"
            "- C'est drôle, chez moi à"
        ),
        prompt_b=(
            "Lucas et Pierre font connaissance dans le wagon-bar. Lucas arrive de Marseille et Pierre arrive de Lille.\n"
            "- Ce train roule vraiment lentement ce soir, remarque Lucas.\n"
            "- C'est toujours pareil dès qu'il pleut sur la ligne.\n"
            "- Au moins on a réussi à trouver deux places assises.\n"
            "- C'est drôle, chez moi à"
        ),
        cand_a=" Marseille",
        cand_b=" Lille",
    ),
    CharPair(
        axis="turn_parity",
        label="Parity 4 vs 5: deep 5-turn tag",
        same_gender=True,
        prompt_a=(
            "Hélène et Julie observent la maison abandonnée depuis la grille.\n"
            "- Tu es sûre qu'il n'y a personne dedans ? chuchote Hélène.\n"
            "- Regarde les volets, ils sont fermés depuis des années.\n"
            "- Pourtant j'ai cru voir bouger un rideau au premier étage.\n"
            "- C'est sûrement juste le vent dans les vitres cassées.\n"
            "- Peu importe, je n'entre pas toute seule, répondit"
        ),
        prompt_b=(
            "Hélène et Julie observent la maison abandonnée depuis la grille.\n"
            "- Tu es sûre qu'il n'y a personne dedans ? chuchote Hélène.\n"
            "- Regarde les volets, ils sont fermés depuis des années.\n"
            "- Pourtant j'ai cru voir bouger un rideau au premier étage.\n"
            "- Peu importe, je n'entre pas toute seule, répondit"
        ),
        cand_a=" Hélène",
        cand_b=" Julie",
    ),
    CharPair(
        axis="turn_parity",
        label="Parity 2 vs 3: instrument fact",
        same_gender=True,
        prompt_a=(
            "Henri et Antoine rangent la scène après la répétition. Henri joue de la guitare et Antoine joue de la batterie.\n"
            "- Le son dans cette petite salle était vraiment bon ce soir, dit Henri.\n"
            "- Oui, le public avait l'air ravi dès le premier morceau.\n"
            "- Attends-moi une minute, je dois encore ranger ma"
        ),
        prompt_b=(
            "Henri et Antoine rangent la scène après la répétition. Henri joue de la guitare et Antoine joue de la batterie.\n"
            "- Le son dans cette petite salle était vraiment bon ce soir, dit Henri.\n"
            "- Attends-moi une minute, je dois encore ranger ma"
        ),
        cand_a=" guitare",
        cand_b=" batterie",
    ),
    CharPair(
        axis="turn_parity",
        label="Parity 3 vs 4: object in bag",
        same_gender=True,
        prompt_a=(
            "Marie et Anne marchent vers la gare. Marie garde les billets et Anne garde les passeports.\n"
            "- On ferait bien d'accélérer un peu le pas, lance Marie.\n"
            "- Ne panique pas, le départ n'est que dans vingt minutes.\n"
            "- Attends, je vérifie que j'ai toujours les"
        ),
        prompt_b=(
            "Marie et Anne marchent vers la gare. Marie garde les billets et Anne garde les passeports.\n"
            "- On ferait bien d'accélérer un peu le pas, lance Marie.\n"
            "- Ne panique pas, le départ n'est que dans vingt minutes.\n"
            "- Oui, mais il y a souvent du monde au contrôle.\n"
            "- Attends, je vérifie que j'ai toujours les"
        ),
        cand_a=" billets",
        cand_b=" passeports",
    ),
    CharPair(
        axis="turn_parity",
        label="Parity 3 vs 4: mixed-gender tag",
        same_gender=False,
        prompt_a=(
            "Claire et Marc s'arrêtent devant la vitrine fermée de la librairie.\n"
            "- Zut, on arrive dix minutes trop tard, soupire Claire.\n"
            "- On pourra toujours revenir demain matin avant le travail.\n"
            "- Tant pis, allons plutôt boire un café, proposa"
        ),
        prompt_b=(
            "Claire et Marc s'arrêtent devant la vitrine fermée de la librairie.\n"
            "- Zut, on arrive dix minutes trop tard, soupire Claire.\n"
            "- On pourra toujours revenir demain matin avant le travail.\n"
            "- Oui, mais j'avais vraiment envie de lire ce roman ce soir.\n"
            "- Tant pis, allons plutôt boire un café, proposa"
        ),
        cand_a=" Claire",
        cand_b=" Marc",
    ),
    CharPair(
        axis="turn_parity",
        label="Parity 4 vs 5: profession in dialogue",
        same_gender=True,
        prompt_a=(
            "Bruno et Olivier discutent à une fête. Bruno est boulanger et Olivier est menuisier.\n"
            "- Tu travailles encore très tôt ces temps-ci ? demande Bruno.\n"
            "- Oui, surtout quand les commandes s'accumulent en fin de mois.\n"
            "- Au moins on ne s'ennuie jamais quand on aime son métier.\n"
            "- C'est vrai, même si le dos finit par tirer le soir.\n"
            "- En tout cas, je suis fier d'être"
        ),
        prompt_b=(
            "Bruno et Olivier discutent à une fête. Bruno est boulanger et Olivier est menuisier.\n"
            "- Tu travailles encore très tôt ces temps-ci ? demande Bruno.\n"
            "- Oui, surtout quand les commandes s'accumulent en fin de mois.\n"
            "- Au moins on ne s'ennuie jamais quand on aime son métier.\n"
            "- En tout cas, je suis fier d'être"
        ),
        cand_a=" boulanger",
        cand_b=" menuisier",
    ),
    # STAGE 3 / AXIS 6: deixis_flip (10 pairs) — je <-> tu / mon <-> ton across turns
    CharPair(
        axis="deixis_flip",
        label="Mon/Ton flip (carnet vs dossier)",
        same_gender=True,
        prompt_a=(
            "Dans le couloir, Marc parle à Julien.\n"
            "- J'ai oublié mon carnet dans le train, avoue Marc, et toi tu as oublié ton dossier au café.\n"
            "- Quelle catastrophe, soupire Julien, il faut absolument que tu retrouves ton"
        ),
        prompt_b=(
            "Dans le couloir, Marc parle à Julien.\n"
            "- J'ai oublié mon carnet dans le train, avoue Marc, et toi tu as oublié ton dossier au café.\n"
            "- Quelle catastrophe, soupire Julien, il faut absolument que je retrouve mon"
        ),
        cand_a=" carnet",
        cand_b=" dossier",
    ),
    CharPair(
        axis="deixis_flip",
        label="Je/Tu music preference (jazz vs rock)",
        same_gender=True,
        prompt_a=(
            "Dans la voiture, Claire sourit à Sophie.\n"
            "- Moi j'écoute toujours du jazz en conduisant, dit Claire, mais toi tu préfères le rock.\n"
            "- C'est exact, répond Sophie, on sait tous que toi tu adores le"
        ),
        prompt_b=(
            "Dans la voiture, Claire sourit à Sophie.\n"
            "- Moi j'écoute toujours du jazz en conduisant, dit Claire, mais toi tu préfères le rock.\n"
            "- C'est exact, répond Sophie, on sait tous que moi j'adore le"
        ),
        cand_a=" jazz",
        cand_b=" rock",
    ),
    CharPair(
        axis="deixis_flip",
        label="Ma/Ta flip (valise vs guitare)",
        same_gender=True,
        prompt_a=(
            "Sur le quai, Paul se tourne vers Thomas.\n"
            "- Je vais porter ma valise tout seul, dit Paul, et toi tu porteras ta guitare.\n"
            "- D'accord, répond Thomas, mais fais attention à ne pas cogner ta"
        ),
        prompt_b=(
            "Sur le quai, Paul se tourne vers Thomas.\n"
            "- Je vais porter ma valise tout seul, dit Paul, et toi tu porteras ta guitare.\n"
            "- D'accord, répond Thomas, mais fais attention à ne pas cogner ma"
        ),
        cand_a=" valise",
        cand_b=" guitare",
    ),
    CharPair(
        axis="deixis_flip",
        label="Je/Tu city origin (Bordeaux vs Strasbourg)",
        same_gender=True,
        prompt_a=(
            "Autour de la table, Léa s'adresse à Camille.\n"
            "- Je suis née à Bordeaux, rappelle Léa, tandis que toi tu es née à Strasbourg.\n"
            "- C'est vrai, sourit Camille, tu me parles toujours de"
        ),
        prompt_b=(
            "Autour de la table, Léa s'adresse à Camille.\n"
            "- Je suis née à Bordeaux, rappelle Léa, tandis que toi tu es née à Strasbourg.\n"
            "- C'est vrai, sourit Camille, je te parle toujours de"
        ),
        cand_a=" Bordeaux",
        cand_b=" Strasbourg",
    ),
    CharPair(
        axis="deixis_flip",
        label="Mes/Tes flip (clés vs lunettes)",
        same_gender=True,
        prompt_a=(
            "Dans l'entrée, Lucas interroge Pierre.\n"
            "- J'ai posé mes clés sur la commode, explique Lucas, et toi tu as posé tes lunettes sur la table.\n"
            "- Je vois, répond Pierre, alors n'oublie surtout pas tes"
        ),
        prompt_b=(
            "Dans l'entrée, Lucas interroge Pierre.\n"
            "- J'ai posé mes clés sur la commode, explique Lucas, et toi tu as posé tes lunettes sur la table.\n"
            "- Je vois, répond Pierre, alors je n'oublie surtout pas mes"
        ),
        cand_a=" clés",
        cand_b=" lunettes",
    ),
    CharPair(
        axis="deixis_flip",
        label="Je/Tu task split (pain vs fromage)",
        same_gender=True,
        prompt_a=(
            "Avant le pique-nique, Hélène écrit à Julie.\n"
            "- J'apporte le pain frais, dit Hélène, et toi tu apportes le fromage.\n"
            "- Parfait, répond Julie, donc tu passes à la boutique pour le"
        ),
        prompt_b=(
            "Avant le pique-nique, Hélène écrit à Julie.\n"
            "- J'apporte le pain frais, dit Hélène, et toi tu apportes le fromage.\n"
            "- Parfait, répond Julie, donc je passe à la boutique pour le"
        ),
        cand_a=" pain",
        cand_b=" fromage",
    ),
    CharPair(
        axis="deixis_flip",
        label="Je/Tu drink flip (cidre vs jus)",
        same_gender=True,
        prompt_a=(
            "À la table du bistrot, Henri sourit à Antoine :\n"
            "- Moi, je commande du cidre, et toi tu commandes du jus.\n"
            "- C'est noté, répond Antoine, donc le serveur t'apporte du"
        ),
        prompt_b=(
            "À la table du bistrot, Henri sourit à Antoine :\n"
            "- Moi, je commande du cidre, et toi tu commandes du jus.\n"
            "- C'est noté, répond Antoine, donc le serveur m'apporte du"
        ),
        cand_a=" cidre",
        cand_b=" jus",
    ),
    CharPair(
        axis="deixis_flip",
        label="Je/Tu weather preference (mer vs montagne)",
        same_gender=True,
        prompt_a=(
            "En feuilletant les brochures, Marie dit à Anne :\n"
            "- Je rêve de partir à la mer cet été, mais toi tu veux aller à la montagne.\n"
            "- On trouvera un compromis, répond Anne, même si tu tiens vraiment à la"
        ),
        prompt_b=(
            "En feuilletant les brochures, Marie dit à Anne :\n"
            "- Je rêve de partir à la mer cet été, mais toi tu veux aller à la montagne.\n"
            "- On trouvera un compromis, répond Anne, même si je tiens vraiment à la"
        ),
        cand_a=" mer",
        cand_b=" montagne",
    ),
    CharPair(
        axis="deixis_flip",
        label="Je/Tu role swap (témoin vs suspect)",
        same_gender=False,
        prompt_a=(
            "Dans le bureau silencieux, Claire fixe Marc droit dans les yeux.\n"
            "- Ici, c'est moi le témoin, lance Claire, et c'est toi le suspect.\n"
            "- Calme-toi, répond Marc, je n'ai jamais nié que tu étais le"
        ),
        prompt_b=(
            "Dans le bureau silencieux, Claire fixe Marc droit dans les yeux.\n"
            "- Ici, c'est moi le témoin, lance Claire, et c'est toi le suspect.\n"
            "- Calme-toi, répond Marc, je n'ai jamais nié que j'étais le"
        ),
        cand_a=" témoin",
        cand_b=" suspect",
    ),
    CharPair(
        axis="deixis_flip",
        label="Mon/Ton pet flip (cheval vs lapin)",
        same_gender=True,
        prompt_a=(
            "Dans la cour de la ferme, Bruno montre l'enclos à Olivier.\n"
            "- Quand j'étais petit, j'avais un cheval, raconte Bruno, et toi tu avais un lapin.\n"
            "- Je m'en souviens très bien, rit Olivier, tu me parlais sans cesse de ton"
        ),
        prompt_b=(
            "Dans la cour de la ferme, Bruno montre l'enclos à Olivier.\n"
            "- Quand j'étais petit, j'avais un cheval, raconte Bruno, et toi tu avais un lapin.\n"
            "- Je m'en souviens très bien, rit Olivier, je te parlais sans cesse de mon"
        ),
        cand_a=" cheval",
        cand_b=" lapin",
    ),
    # STAGE 3 / AXIS 7: epistemic_split (10 pairs) — Asymmetric knowledge / ToM
    CharPair(
        axis="epistemic_split",
        label="Moved letter (tiroir vs livre)",
        same_gender=True,
        prompt_a=(
            "Avant de quitter l'appartement, Claire a caché la lettre dans le tiroir du bureau. "
            "Pendant son absence, sa sœur Sophie a déplacé la lettre pour la glisser dans le livre bleu sans la prévenir. "
            "Le soir venu, pour chercher la lettre, Claire ouvre le"
        ),
        prompt_b=(
            "Avant de quitter l'appartement, Claire a caché la lettre dans le tiroir du bureau. "
            "Pendant son absence, sa sœur Sophie a déplacé la lettre pour la glisser dans le livre bleu sans la prévenir. "
            "Le soir venu, pour chercher la lettre, Sophie ouvre le"
        ),
        cand_a=" tiroir",
        cand_b=" livre",
    ),
    CharPair(
        axis="epistemic_split",
        label="Moved passport (coffre vs sac)",
        same_gender=True,
        prompt_a=(
            "Hier soir, Marc a rangé le passeport dans le coffre de la chambre puis est parti dormir. "
            "À l'aube, pendant que Marc dormait encore, Julien a pris le passeport pour le mettre dans le sac de voyage. "
            "Avant de partir, pour prendre le passeport, Marc regarde dans le"
        ),
        prompt_b=(
            "Hier soir, Marc a rangé le passeport dans le coffre de la chambre puis est parti dormir. "
            "À l'aube, pendant que Marc dormait encore, Julien a pris le passeport pour le mettre dans le sac de voyage. "
            "Avant de partir, pour prendre le passeport, Julien regarde dans le"
        ),
        cand_a=" coffre",
        cand_b=" sac",
    ),
    CharPair(
        axis="epistemic_split",
        label="Changed meeting place (parc vs musée)",
        same_gender=True,
        prompt_a=(
            "Le matin, Léa et Camille ont convenu de se retrouver devant le parc à quinze heures. "
            "À midi, Camille apprend que le rendez-vous est déplacé devant le musée, mais le téléphone de Léa est éteint et elle ne reçoit aucun message. "
            "À quinze heures, Léa se rend devant le"
        ),
        prompt_b=(
            "Le matin, Léa et Camille ont convenu de se retrouver devant le parc à quinze heures. "
            "À midi, Camille apprend que le rendez-vous est déplacé devant le musée, mais le téléphone de Léa est éteint et elle ne reçoit aucun message. "
            "À quinze heures, Camille se rend devant le"
        ),
        cand_a=" parc",
        cand_b=" musée",
    ),
    CharPair(
        axis="epistemic_split",
        label="Swapped jar contents (sucre vs sel)",
        same_gender=True,
        prompt_a=(
            "Dans la cuisine, Paul remplit le bocal blanc avec du sucre puis sort acheter du lait. "
            "Pour lui faire une farce en son absence, Thomas vide le bocal et le remplit avec du sel. "
            "De retour dans la cuisine, Paul est certain que le bocal blanc contient du"
        ),
        prompt_b=(
            "Dans la cuisine, Paul remplit le bocal blanc avec du sucre puis sort acheter du lait. "
            "Pour lui faire une farce en son absence, Thomas vide le bocal et le remplit avec du sel. "
            "De retour dans la cuisine, Thomas est certain que le bocal blanc contient du"
        ),
        cand_a=" sucre",
        cand_b=" sel",
    ),
    CharPair(
        axis="epistemic_split",
        label="Changed train platform (quai trois vs neuf)",
        same_gender=True,
        prompt_a=(
            "Sur le billet de Lucas et Pierre, le train est annoncé sur le quai trois. "
            "Pendant que Lucas achète un journal dehors sans rien entendre, le haut-parleur annonce à Pierre que le départ est déplacé sur le quai neuf. "
            "À l'heure du départ, Lucas se dirige vers le quai"
        ),
        prompt_b=(
            "Sur le billet de Lucas et Pierre, le train est annoncé sur le quai trois. "
            "Pendant que Lucas achète un journal dehors sans rien entendre, le haut-parleur annonce à Pierre que le départ est déplacé sur le quai neuf. "
            "À l'heure du départ, Pierre se dirige vers le quai"
        ),
        cand_a=" trois",
        cand_b=" neuf",
    ),
    CharPair(
        axis="epistemic_split",
        label="Swapped birthday gift (bracelet vs collier)",
        same_gender=True,
        prompt_a=(
            "Hélène a emballé un bracelet dans la boîte dorée puis est descendue ouvrir aux invités. "
            "Sans la prévenir, Julie a échangé le cadeau à l'intérieur pour y déposer un collier. "
            "En prenant la boîte dorée, Hélène pense qu'elle contient un"
        ),
        prompt_b=(
            "Hélène a emballé un bracelet dans la boîte dorée puis est descendue ouvrir aux invités. "
            "Sans la prévenir, Julie a échangé le cadeau à l'intérieur pour y déposer un collier. "
            "En prenant la boîte dorée, Julie pense qu'elle contient un"
        ),
        cand_a=" bracelet",
        cand_b=" collier",
    ),
    CharPair(
        axis="epistemic_split",
        label="Changed departure day (lundi vs jeudi)",
        same_gender=True,
        prompt_a=(
            "Le directeur avait annoncé la réunion pour lundi, mais Henri est parti tôt avant la fin de la journée. "
            "Dix minutes plus tard, on prévient Antoine que la réunion est finalement reportée à jeudi. "
            "Le soir venu, Henri note la réunion dans son agenda pour"
        ),
        prompt_b=(
            "Le directeur avait annoncé la réunion pour lundi, mais Henri est parti tôt avant la fin de la journée. "
            "Dix minutes plus tard, on prévient Antoine que la réunion est finalement reportée à jeudi. "
            "Le soir venu, Antoine note la réunion dans son agenda pour"
        ),
        cand_a=" lundi",
        cand_b=" jeudi",
    ),
    CharPair(
        axis="epistemic_split",
        label="Hidden key moved (jardin vs garage)",
        same_gender=True,
        prompt_a=(
            "Marie laisse toujours le double des clés caché dans le jardin avant de partir en week-end. "
            "Cette fois-ci, après son départ, Anne a préféré déplacer les clés pour les cacher dans le garage. "
            "En rentrant tard dimanche soir, Marie cherche les clés dans le"
        ),
        prompt_b=(
            "Marie laisse toujours le double des clés caché dans le jardin avant de partir en week-end. "
            "Cette fois-ci, après son départ, Anne a préféré déplacer les clés pour les cacher dans le garage. "
            "En rentrant tard dimanche soir, Anne cherche les clés dans le"
        ),
        cand_a=" jardin",
        cand_b=" garage",
    ),
    CharPair(
        axis="epistemic_split",
        label="Secret envelope swap (contrat vs poème)",
        same_gender=False,
        prompt_a=(
            "Claire glisse un contrat dans l'enveloppe jaune puis quitte son bureau pour déjeuner. "
            "En cachette, Marc retire la feuille et la remplace par un poème avant de refermer l'enveloppe. "
            "En reprenant l'enveloppe jaune, Claire est sûre qu'elle contient un"
        ),
        prompt_b=(
            "Claire glisse un contrat dans l'enveloppe jaune puis quitte son bureau pour déjeuner. "
            "En cachette, Marc retire la feuille et la remplace par un poème avant de refermer l'enveloppe. "
            "En reprenant l'enveloppe jaune, Marc est sûr qu'elle contient un"
        ),
        cand_a=" contrat",
        cand_b=" poème",
    ),
    CharPair(
        axis="epistemic_split",
        label="Secret destination change (Nice vs Tours)",
        same_gender=True,
        prompt_a=(
            "Tout le monde croyait que le cousin déménageait à Nice, et Bruno n'a rien entendu d'autre depuis un mois. "
            "Hier soir, le cousin a appelé Olivier en secret pour lui révéler qu'il s'installait finalement à Tours. "
            "En envoyant sa carte postale, Bruno l'adresse à"
        ),
        prompt_b=(
            "Tout le monde croyait que le cousin déménageait à Nice, et Bruno n'a rien entendu d'autre depuis un mois. "
            "Hier soir, le cousin a appelé Olivier en secret pour lui révéler qu'il s'installait finalement à Tours. "
            "En envoyant sa carte postale, Olivier l'adresse à"
        ),
        cand_a=" Nice",
        cand_b=" Tours",
    ),
)

DIALOGUE_SCENES: tuple[DialogueScene, ...] = (
    DialogueScene(
        tag="reunion_cafe",
        char_a="Claire",
        char_b="Julien",
        prompt=(
            "[Scène : Claire et Julien se retrouvent dans un petit café sous la pluie après trois mois de silence.]\n"
            "Claire : Tu m'as demandé de venir, alors parle.\n"
            "Julien : Je voulais d'abord savoir si tu m'en voulais encore.\n"
            "Claire :"
        ),
    ),
    DialogueScene(
        tag="detective_alibi",
        char_a="Maigret",
        char_b="Moreau",
        prompt=(
            "[Scène : Dans un bureau enfumé, le commissaire Maigret interroge monsieur Moreau sur la nuit du vol.]\n"
            "Maigret : Vous affirmez être rentré chez vous à vingt-deux heures précises.\n"
            "Moreau : C'est la stricte vérité, j'ai croisé ma voisine dans l'escalier.\n"
            "Maigret :"
        ),
    ),
    DialogueScene(
        tag="sisters_secret",
        char_a="Léa",
        char_b="Camille",
        prompt=(
            "[Scène : Dans la cuisine familiale tard le soir, Léa confronte sa sœur Camille au sujet d'une lettre cachée.]\n"
            "Léa : Depuis combien de temps tu caches cette enveloppe dans le tiroir ?\n"
            "Camille : Je voulais t'éviter une mauvaise surprise avant ton départ.\n"
            "Léa :"
        ),
    ),
    DialogueScene(
        tag="bookstore_banter",
        char_a="Sophie",
        char_b="Marc",
        prompt=(
            "[Scène : Dans les rayons étroits d'une vieille librairie, Sophie et Marc saisissent en même temps le dernier exemplaire d'un roman.]\n"
            "Marc : Je crois que je l'ai vu une seconde avant vous.\n"
            "Sophie : Une seconde, ça ne suffit pas pour gagner un duel en librairie.\n"
            "Marc :"
        ),
    ),
    DialogueScene(
        tag="late_night_confession",
        char_a="Hélène",
        char_b="Paul",
        prompt=(
            "[Scène : Dans la pénombre du salon, un verre de vin à la main, Hélène et Paul parlent enfin à cœur ouvert.]\n"
            "Hélène : Tu sais très bien pourquoi je t'ai demandé de rester ce soir.\n"
            "Paul : J'avais peur de mal interpréter ton regard.\n"
            "Hélène :"
        ),
    ),
    DialogueScene(
        tag="train_departure",
        char_a="Lucas",
        char_b="Thomas",
        prompt=(
            "[Scène : Sur le quai d'une gare animée, Lucas et Thomas cherchent les billets à cinq minutes du départ.]\n"
            "Lucas : Dis-moi que tu n'as pas laissé l'enveloppe sur la table du salon.\n"
            "Thomas : Respire, je l'ai rangée dans la poche extérieure de mon sac.\n"
            "Lucas :"
        ),
    ),
    DialogueScene(
        tag="old_friends_debt",
        char_a="Henri",
        char_b="Antoine",
        prompt=(
            "[Scène : À la terrasse d'un bistrot, Henri retrouve son vieil ami Antoine après une dispute d'argent.]\n"
            "Henri : Je ne suis pas venu pour te faire la morale, mais j'ai besoin d'une réponse franche.\n"
            "Antoine : Je sais que j'aurais dû t'appeler plus tôt au lieu de disparaître.\n"
            "Henri :"
        ),
    ),
    DialogueScene(
        tag="midnight_call",
        char_a="Marie",
        char_b="Anne",
        prompt=(
            "[Scène : Il est minuit passé quand Marie décroche le téléphone ; son amie Anne l'appelle depuis le port.]\n"
            "Anne : Excuse-moi de te réveiller, j'ai vraiment besoin de ton aide.\n"
            "Marie : Qu'est-ce qui s'est passé ? Tu trembles au téléphone.\n"
            "Anne :"
        ),
    ),
)

SPEAKER_LINE_RE = re.compile(r"^\s*([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'-]{1,22})\s*:(.*)$")


def audit_prompts(bpe: BPE | None = None) -> None:
    """Fail fast if any prompt contains OOD em/en-dashes, trailing spaces, or broken symmetry."""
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

    assert len(CHAR_PAIRS) == 80, f"Expected 80 counterbalanced char pairs, got {len(CHAR_PAIRS)}"
    counts = {ax: 0 for ax in CHAR_AXES_ORDER}
    seen_labels: set[str] = set()
    for p in CHAR_PAIRS:
        assert p.axis in counts, f"Unknown char axis: {p.axis}"
        counts[p.axis] += 1
        key = f"{p.axis}/{p.label}"
        assert key not in seen_labels, f"Duplicate char label: {key}"
        seen_labels.add(key)
        assert p.prompt_a != p.prompt_b, f"Identical prompts in {key}"
        assert p.cand_a != p.cand_b, f"Identical candidates in {key}"
        if p.prompt_a.endswith(("\n", "-")):
            assert p.prompt_b.endswith(p.prompt_a[-1]), f"Mismatched boundary in {key}"
            assert not p.cand_a.startswith(" ") and not p.cand_b.startswith(" "), f"Unexpected leading space in {key}"
        else:
            assert p.cand_a.startswith(" ") and p.cand_b.startswith(" "), f"Candidates must start with space in {key}"
        for pr in (p.prompt_a, p.prompt_b):
            assert "—" not in pr and "–" not in pr, f"OOD dash in {key}"
            assert not pr.endswith(" "), f"Trailing space in {key}"
        if bpe is not None:
            assert len(bpe.encode_text(p.cand_a)) >= 1, f"Empty cand_a in {key}"
            assert len(bpe.encode_text(p.cand_b)) >= 1, f"Empty cand_b in {key}"
    for ax, n in counts.items():
        assert n == 10, f"Char axis {ax} has {n} pairs (expected 10)"
    for sc in DIALOGUE_SCENES:
        assert "—" not in sc.prompt and "–" not in sc.prompt, f"OOD dash in scene {sc.tag}"
        assert not sc.prompt.endswith(" "), f"Trailing space in scene {sc.tag}"
        assert sc.char_a != sc.char_b


def load_french_lexicon(path: Path | None = None) -> set[str]:
    if path is None:
        from papote.paths import resolve_asset

        resolved = resolve_asset("lexicon")
        if resolved is None:
            return set()
        path = resolved
    elif not path.is_file():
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
    cache = (
        model.make_kv_cache(1, max_seq_len=ctx, device=device)
        if hasattr(model, "make_kv_cache")
        else None
    )

    for _ in range(max_new_tokens):
        with amp_ctx:
            if cache is not None:
                logits = cache.step_window(model, ids[-ctx:], last_only=True)[0, 0].float()
            else:
                x = torch.tensor([ids[-ctx:]], dtype=torch.long, device=device)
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


def _bootstrap_ci(values: list[float] | np.ndarray, *, n_boot: int = 5000, seed: int = 42) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def paired_bootstrap_delta(
    vals_a: list[float] | np.ndarray,
    vals_b: list[float] | np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return ``(delta, ci_lo, ci_hi)`` for ``mean(A - B)`` via paired bootstrap."""
    diff = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    return _bootstrap_ci(diff, n_boot=n_boot, seed=seed)


def assess_chat_readiness(pairs_res: dict) -> dict:
    """Classify a model along the 4-level character/turn-tracking readiness ladder.

    Evaluated strictly on 2x2 counterbalanced pairs (uniform chance = 25% strict-pair
    accuracy and 0.0 tracking margin; naive recency/prior copying = 0% strict):
      - **PLOT_COT_READY**: Stage 1 >= 80%, Stage 2 >= 75% (Δ >= +1.2), and
        Stage 3 >= 70% (Δ >= +1.0) with no axis < 50%.
      - **CHAT_READY**: Stage 1 >= 70% (Δ >= +1.0) and Stage 2 >= 65% (Δ >= +0.8)
        with ``attr_binding`` and ``script_dialogue`` >= 60%.
      - **SYNTAX_ONLY**: Stage 1 >= 50% (Δ >= +0.5), but Stage 2 < 65%.
      - **PRE_TURN**: Below ``SYNTAX_ONLY``.
    """
    st = pairs_res["by_stage"]
    by_ax = pairs_res["by_axis"]
    s1_p, s1_m = st["stage1_turn"]["strict_pair_pct"], st["stage1_turn"]["track_margin"]
    s2_p, s2_m = st["stage2_binding"]["strict_pair_pct"], st["stage2_binding"]["track_margin"]
    s3_p, s3_m = st["stage3_perspective"]["strict_pair_pct"], st["stage3_perspective"]["track_margin"]

    weak_s2 = [ax for ax in CHAR_STAGES["stage2_binding"] if by_ax[ax]["strict_pair_pct"] < 60.0]
    collapsed = [ax for ax in CHAR_AXES_ORDER if by_ax[ax]["strict_pair_pct"] < 50.0]

    if s1_p >= 80.0 and s2_p >= 75.0 and s2_m >= 1.20 and s3_p >= 70.0 and s3_m >= 1.00 and not collapsed:
        verdict = "PLOT_COT_READY"
        reason = "Turn mechanics, 2-character binding/roles, parity, deixis, and epistemic split all solid."
    elif (
        s1_p >= 70.0
        and s1_m >= 1.00
        and s2_p >= 65.0
        and s2_m >= 0.80
        and by_ax["attr_binding"]["strict_pair_pct"] >= 60.0
        and by_ax["script_dialogue"]["strict_pair_pct"] >= 60.0
        and by_ax["prose_attribution"]["strict_pair_pct"] >= 60.0
    ):
        verdict = "CHAT_READY"
        reason = (
            f"Stage 1 turn mechanics ({s1_p:.0f}%) and Stage 2 character binding ({s2_p:.0f}%, Δ={s2_m:+.2f}) passed; "
            f"Stage 3 perspective ({s3_p:.0f}%, Δ={s3_m:+.2f}) still maturing."
        )
    elif s1_p >= 50.0 and s1_m >= 0.50:
        verdict = "SYNTAX_ONLY"
        reason = (
            f"Alternates surface turns (Stage 1={s1_p:.0f}%, Δ={s1_m:+.2f}) "
            f"but lacks 2-character binding (Stage 2={s2_p:.0f}%, Δ={s2_m:+.2f}; Stage 3={s3_p:.0f}%, Δ={s3_m:+.2f})."
        )
    else:
        verdict = "PRE_TURN"
        reason = (
            f"Not yet reliably alternating 2 speakers (Stage 1={s1_p:.0f}%, Δ={s1_m:+.2f}; "
            f"Stage 2={s2_p:.0f}%, Δ={s2_m:+.2f})."
        )

    return {
        "verdict": verdict,
        "reason": reason,
        "weak_stage2_axes": weak_s2,
        "collapsed_axes": collapsed,
    }


@torch.no_grad()
def run_char_pairs(
    model: torch.nn.Module,
    bpe_or_tok,
    device: torch.device,
    *,
    is_hf: bool = False,
    n_boot: int = 5000,
) -> dict:
    """Evaluate all 70 counterbalanced 2x2 character/turn pairs (140 exact queries)."""
    score_fn = _seq_logprob_hf if is_hf else _seq_logprob_papote
    per_axis: dict[str, list[dict]] = {ax: [] for ax in CHAR_AXES_ORDER}

    strict_arr: list[float] = []
    contrast_arr: list[float] = []
    single_arr: list[float] = []
    margin_arr: list[float] = []
    skew_arr: list[float] = []
    same_g_strict: list[float] = []
    mixed_g_strict: list[float] = []

    for pair in CHAR_PAIRS:
        base_a = score_fn(model, bpe_or_tok, pair.prompt_a, device)
        lp_aa = score_fn(model, bpe_or_tok, pair.prompt_a + pair.cand_a, device) - base_a
        lp_ab = score_fn(model, bpe_or_tok, pair.prompt_a + pair.cand_b, device) - base_a
        m_a = lp_aa - lp_ab

        base_b = score_fn(model, bpe_or_tok, pair.prompt_b, device)
        lp_bb = score_fn(model, bpe_or_tok, pair.prompt_b + pair.cand_b, device) - base_b
        lp_ba = score_fn(model, bpe_or_tok, pair.prompt_b + pair.cand_a, device) - base_b
        m_b = lp_bb - lp_ba

        track_margin = 0.5 * (m_a + m_b)
        skew = 0.5 * (m_a - m_b) if pair.first_is_a else 0.5 * (m_b - m_a)
        strict_ok = (m_a > 0.0) and (m_b > 0.0)
        contrast_ok = track_margin > 0.0

        per_axis[pair.axis].append({
            "label": pair.label,
            "same_gender": pair.same_gender,
            "cand_a": pair.cand_a,
            "cand_b": pair.cand_b,
            "m_a": round(m_a, 4),
            "m_b": round(m_b, 4),
            "track_margin": round(track_margin, 4),
            "skew": round(skew, 4),
            "strict_ok": strict_ok,
            "contrast_ok": contrast_ok,
        })
        strict_arr.append(1.0 if strict_ok else 0.0)
        contrast_arr.append(1.0 if contrast_ok else 0.0)
        single_arr.extend([1.0 if m_a > 0.0 else 0.0, 1.0 if m_b > 0.0 else 0.0])
        margin_arr.append(track_margin)
        skew_arr.append(skew)
        (same_g_strict if pair.same_gender else mixed_g_strict).append(1.0 if strict_ok else 0.0)

    def _agg(items: list[dict]) -> dict:
        n = len(items)
        n_strict = sum(1 for r in items if r["strict_ok"])
        n_contrast = sum(1 for r in items if r["contrast_ok"])
        n_single = sum((1 if r["m_a"] > 0 else 0) + (1 if r["m_b"] > 0 else 0) for r in items)
        return {
            "strict_pair_pct": round(100.0 * n_strict / n, 1),
            "n_strict": n_strict,
            "n_pairs": n,
            "contrast_pct": round(100.0 * n_contrast / n, 1),
            "single_acc_pct": round(100.0 * n_single / (2 * n), 1),
            "track_margin": round(float(np.mean([r["track_margin"] for r in items])), 4),
            "mean_skew": round(float(np.mean([r["skew"] for r in items])), 4),
            "mean_abs_skew": round(float(np.mean([abs(r["skew"]) for r in items])), 4),
        }

    by_axis = {ax: _agg(per_axis[ax]) for ax in CHAR_AXES_ORDER}
    by_stage = {
        st_name: _agg([r for ax in axes for r in per_axis[ax]])
        for st_name, axes in CHAR_STAGES.items()
    }
    s_mean, s_lo, s_hi = _bootstrap_ci([100.0 * x for x in strict_arr], n_boot=n_boot)
    m_mean, m_lo, m_hi = _bootstrap_ci(margin_arr, n_boot=n_boot)

    out = {
        "n_pairs": len(CHAR_PAIRS),
        "n_queries": 2 * len(CHAR_PAIRS),
        "n_strict": int(sum(strict_arr)),
        "strict_pair_pct": round(s_mean, 1),
        "strict_ci95": [round(s_lo, 1), round(s_hi, 1)],
        "n_contrast": int(sum(contrast_arr)),
        "contrast_pct": round(100.0 * float(np.mean(contrast_arr)), 1),
        "single_acc_pct": round(100.0 * float(np.mean(single_arr)), 1),
        "track_margin": round(m_mean, 4),
        "track_margin_ci95": [round(m_lo, 4), round(m_hi, 4)],
        "mean_skew": round(float(np.mean(skew_arr)), 4),
        "mean_abs_skew": round(float(np.mean(np.abs(skew_arr))), 4),
        "same_gender_strict_pct": round(100.0 * float(np.mean(same_g_strict)), 1) if same_g_strict else 0.0,
        "mixed_gender_strict_pct": round(100.0 * float(np.mean(mixed_g_strict)), 1) if mixed_g_strict else 0.0,
        "by_stage": by_stage,
        "by_axis": by_axis,
        "pair_strict_vec": strict_arr,
        "pair_margin_vec": [round(x, 5) for x in margin_arr],
        "details": per_axis,
    }
    out["readiness"] = assess_chat_readiness(out)
    return out


def analyze_dialogue_rollout(
    scene: DialogueScene,
    continuation: str,
    gen_ids: list[int],
    lexicon: set[str] | None = None,
) -> dict:
    """Parse generated ``Nom :`` turns and compute objective multi-turn structural metrics."""
    prompt_last_line = scene.prompt.splitlines()[-1]
    m0 = SPEAKER_LINE_RE.match(prompt_last_line)
    init_speaker = m0.group(1) if m0 else scene.char_a
    full_tail = prompt_last_line + continuation

    turns: list[tuple[str, str]] = []
    for raw_line in full_tail.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = SPEAKER_LINE_RE.match(line)
        if m:
            turns.append((m.group(1), m.group(2).strip()))
        elif turns:
            sp, txt = turns[-1]
            turns[-1] = (sp, (txt + " " + line).strip())

    gen_turns = turns[1:]
    cast = {scene.char_a.lower(), scene.char_b.lower()}

    n_transitions = max(len(turns) - 1, 0)
    n_alt = 0
    n_clean_alt = 0
    for i in range(1, len(turns)):
        prev_sp = turns[i - 1][0].lower()
        cur_sp = turns[i][0].lower()
        if cur_sp != prev_sp:
            n_alt += 1
            if cur_sp in cast and prev_sp in cast:
                n_clean_alt += 1

    in_cast = sum(1 for sp, _ in gen_turns if sp.lower() in cast)
    cast_fidelity_pct = 100.0 * in_cast / len(gen_turns) if gen_turns else 0.0
    alt_rate_pct = 100.0 * n_alt / n_transitions if n_transitions > 0 else 0.0
    clean_alt_pct = 100.0 * n_clean_alt / n_transitions if n_transitions > 0 else 0.0

    pat_a = re.compile(rf"(?:,\s*|^\s*){re.escape(scene.char_a)}(?:\s*[,!?\.…])", re.IGNORECASE)
    pat_b = re.compile(rf"(?:,\s*|^\s*){re.escape(scene.char_b)}(?:\s*[,!?\.…])", re.IGNORECASE)
    self_addr = 0
    other_addr = 0
    for sp, body in turns:
        sp_l = sp.lower()
        if sp_l == scene.char_a.lower():
            if pat_a.search(body):
                self_addr += 1
            if pat_b.search(body):
                other_addr += 1
        elif sp_l == scene.char_b.lower():
            if pat_b.search(body):
                self_addr += 1
            if pat_a.search(body):
                other_addr += 1

    tm = text_metrics(continuation, gen_ids, lexicon)
    return {
        "tag": scene.tag,
        "cast": [scene.char_a, scene.char_b],
        "init_speaker": init_speaker,
        "n_gen_turns": len(gen_turns),
        "speakers": [sp for sp, _ in turns],
        "alt_rate_pct": round(alt_rate_pct, 1),
        "cast_fidelity_pct": round(cast_fidelity_pct, 1),
        "clean_alt_pct": round(clean_alt_pct, 1),
        "vocative_self": self_addr,
        "vocative_other": other_addr,
        **tm,
    }


@torch.no_grad()
def run_dialogue_rollouts(
    model: torch.nn.Module,
    bpe_or_tok,
    device: torch.device,
    *,
    is_hf: bool = False,
    max_new_tokens: int = 160,
    temperature: float = 0.75,
    top_p: float = 0.90,
    seed: int = 5100,
    lexicon: set[str] | None = None,
) -> tuple[dict, str]:
    """Roll out all 8 2-character ``Nom :`` scenes and score multi-turn stability."""
    lex = lexicon if lexicon is not None else load_french_lexicon()
    items = []
    transcript_blocks = []
    for idx, sc in enumerate(DIALOGUE_SCENES):
        if is_hf:
            cont, gids = _generate_hf(
                model, bpe_or_tok, sc.prompt, device,
                max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, seed=seed + idx,
            )
        else:
            cont, gids = generate_continuation(
                model, bpe_or_tok, sc.prompt,
                max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, seed=seed + idx,
                return_ids=True,
            )
        met = analyze_dialogue_rollout(sc, cont, gids, lex)
        items.append(met)
        transcript_blocks.append(
            f"=== [{sc.tag} | turns={met['n_gen_turns']} clean_alt={met['clean_alt_pct']}% "
            f"cast={met['cast_fidelity_pct']}% rep4={met['rep4_pct']}% nw4={met['nw4_pct']}%] ===\n"
            f"{sc.prompt}{cont}\n"
        )

    tot_self = sum(r["vocative_self"] for r in items)
    tot_other = sum(r["vocative_other"] for r in items)
    summary = {
        "n_scenes": len(items),
        "mean_gen_turns": round(float(np.mean([r["n_gen_turns"] for r in items])), 2),
        "mean_alt_rate_pct": round(float(np.mean([r["alt_rate_pct"] for r in items])), 1),
        "mean_cast_fidelity_pct": round(float(np.mean([r["cast_fidelity_pct"] for r in items])), 1),
        "mean_clean_alt_pct": round(float(np.mean([r["clean_alt_pct"] for r in items])), 1),
        "vocative_self_total": tot_self,
        "vocative_other_total": tot_other,
        "mean_rep4_pct": round(float(np.mean([r["rep4_pct"] for r in items])), 2),
        "mean_nw4_pct": round(float(np.mean([r["nw4_pct"] for r in items])), 2),
        "scenes": items,
    }
    return summary, "\n".join(transcript_blocks)


def format_char_pairs_line(name: str, res: dict) -> str:
    """Compact single-line summary for Character & Turn-Tracking Chat-Readiness."""
    st = res["by_stage"]
    s1 = st["stage1_turn"]
    s2 = st["stage2_binding"]
    s3 = st["stage3_perspective"]
    verdict = res["readiness"]["verdict"]
    return (
        f"[CHAR ] {name:34s} | All={res['n_strict']:2d}/{res['n_pairs']} ({res['strict_pair_pct']:4.1f}%, Δ={res['track_margin']:+5.2f}) "
        f"| S1={s1['strict_pair_pct']:4.0f}%({s1['track_margin']:+5.2f}) "
        f"S2={s2['strict_pair_pct']:4.0f}%({s2['track_margin']:+5.2f}) "
        f"S3={s3['strict_pair_pct']:4.0f}%({s3['track_margin']:+5.2f}) | {verdict}"
    )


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
    ap = argparse.ArgumentParser(
        description="Soul Probes v2 (40 minimal pairs + 80 character/turn 2x2 pairs + 60 open probes + 8 vibe + 8 dialogue scenes)."
    )
    ap.add_argument("--ckpt", "--checkpoint", dest="ckpt", nargs="*", default=[], help="Papote checkpoint path(s)")
    ap.add_argument("--hf-model", nargs="*", default=[], help="Optional HuggingFace model repo/path(s)")
    ap.add_argument("--mode", choices=["all", "pairs", "char", "open", "vibe", "dialogue"], default="all")
    ap.add_argument("--suite", nargs="*", default=None, help="Subset of open suites to run")
    ap.add_argument("--ref", default=None, help="Reference run name for paired bootstrap deltas on char pairs")
    ap.add_argument("--bpe", default=None, help="Optional BPE override")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-refs", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--vibe-out", default=None)
    args = ap.parse_args()

    audit_prompts(BPE.load(str(args.bpe or DEFAULT_BPE)) if Path(args.bpe or DEFAULT_BPE).is_file() else None)
    if not args.ckpt and not args.hf_model:
        print(
            f"[AUDIT OK] {len(MINIMAL_PAIRS)} minimal pairs + {len(CHAR_PAIRS)} character/turn 2x2 pairs + "
            f"{sum(len(v) for v in PROBE_SUITES.values())} open probes + {len(VIBE_PROMPTS)} vibe scenes + "
            f"{len(DIALOGUE_SCENES)} multi-turn dialogue scenes."
        )
        if not args.no_refs:
            _print_probe_refs()
        return

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lex = load_french_lexicon()
    all_res = {}
    all_vibe = []

    def _run_model(name: str, model, tok, *, is_hf: bool, meta: dict):
        t0 = time.time()
        rec: dict = dict(meta)
        if args.mode in ("all", "pairs"):
            mp = run_minimal_pairs(model, tok, device, is_hf=is_hf)
            rec["minimal_pairs"] = mp
            print(
                f"[PAIRS] {name:34s} | ALL={mp['n_ok']}/{mp['n_tot']} ({mp['overall_acc_pct']:.1f}%, Δ={mp['mean_margin']:+.3f}) | "
                f"SOUL={mp['soul_n_ok']}/{mp['soul_n_tot']} ({mp['soul_acc_pct']:.1f}%, Δ={mp['soul_mean_margin']:+.3f}) | "
                + " ".join(f"{k[:4]}={v['acc_pct']:.0f}%" for k, v in mp["by_axis"].items()),
                flush=True,
            )
        if args.mode in ("all", "char"):
            cp = run_char_pairs(model, tok, device, is_hf=is_hf)
            rec["char_pairs"] = cp
            print(format_char_pairs_line(name, cp), flush=True)
            print(
                "        axes: "
                + "  ".join(
                    f"{CHAR_AXIS_SHORT[ax]}={cp['by_axis'][ax]['strict_pair_pct']:4.0f}%({cp['by_axis'][ax]['track_margin']:+.2f})"
                    for ax in CHAR_AXES_ORDER
                ),
                flush=True,
            )
        if not is_hf and args.mode in ("all", "open"):
            op = run_probes(model, tok, args.suite, lexicon=lex)
            rec["open_probes"] = op
            r4s = [it["rep4_pct"] for items in op.values() for it in items]
            nws = [it["nw4_pct"] for items in op.values() for it in items]
            print(f"[OPEN ] {name:34s} | mean_rep4={np.mean(r4s):.2f}% mean_nw4={np.mean(nws):.2f}% ({time.time()-t0:.1f}s)", flush=True)
        if args.mode in ("all", "vibe"):
            vsum, vtxt = run_vibe_check(model, tok, device, is_hf=is_hf, lexicon=lex)
            rec["vibe_summary"] = vsum
            all_vibe.append(f"================ {name} (VIBE) ================\n\n{vtxt}")
            print(
                f"[VIBE ] {name:34s} | vibe_rep4={vsum['mean_rep4_pct']}% dist3={vsum['mean_dist3']} "
                f"nw4={vsum['mean_nw4_pct']}% greedy_rep4={vsum['greedy_mean_rep4_pct']}%",
                flush=True,
            )
        if args.mode in ("all", "dialogue"):
            dsum, dtxt = run_dialogue_rollouts(model, tok, device, is_hf=is_hf, lexicon=lex)
            rec["dialogue_rollouts"] = dsum
            all_vibe.append(f"================ {name} (DIALOGUE) ================\n\n{dtxt}")
            print(
                f"[DLG  ] {name:34s} | turns={dsum['mean_gen_turns']:4.1f} | clean_alt={dsum['mean_clean_alt_pct']:5.1f}% "
                f"| cast={dsum['mean_cast_fidelity_pct']:5.1f}% | self_voc={dsum['vocative_self_total']}/{dsum['vocative_self_total'] + dsum['vocative_other_total']} "
                f"| rep4={dsum['mean_rep4_pct']:5.2f}% nw4={dsum['mean_nw4_pct']:4.2f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )
        all_res[name] = rec

    for cpath in args.ckpt:
        name = Path(cpath).stem
        model, bpe = load_checkpoint(cpath, bpe_path=args.bpe, device=device)
        _run_model(name, model, bpe, is_hf=False, meta={"ckpt": str(cpath)})
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for repo in args.hf_model:
        from papote.eval import _load_hf_model

        name = Path(repo).name
        model, tok = _load_hf_model(repo, device)
        _run_model(name, model, tok, is_hf=True, meta={"hf_model": repo})
        del model, tok
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    char_names = [k for k, v in all_res.items() if "char_pairs" in v]
    if len(char_names) >= 2:
        ref_name = args.ref if args.ref in all_res else char_names[0]
        ref_p = all_res[ref_name]["char_pairs"]
        print(f"\n=== CHARACTER/TURN PAIRED BOOTSTRAP vs {ref_name} (5,000 resamples across {ref_p['n_pairs']} pairs) ===")
        for name in char_names:
            if name == ref_name:
                continue
            cur_p = all_res[name]["char_pairs"]
            ds, slo, shi = paired_bootstrap_delta(
                [100.0 * x for x in cur_p["pair_strict_vec"]],
                [100.0 * x for x in ref_p["pair_strict_vec"]],
            )
            dm, mlo, mhi = paired_bootstrap_delta(cur_p["pair_margin_vec"], ref_p["pair_margin_vec"])
            sig_s = "*" if (slo > 0 or shi < 0) else ""
            sig_m = "*" if (mlo > 0 or mhi < 0) else ""
            print(
                f"  {name:34s} | ΔStrict={ds:+5.1f}pt [{slo:+5.1f}, {shi:+5.1f}]{sig_s:1s} "
                f"| ΔMargin={dm:+6.3f} [{mlo:+6.3f}, {mhi:+6.3f}]{sig_m:1s}"
            )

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
