"""Creative capability, story-craft, Vinyals Q&A, and psychology probe battery for Papote checkpoints.

Examples:
  # Run all suites on a single checkpoint
  uv run python -m papote.probe --checkpoint model_wsd_final/ckpt_1000.pth

  # Compare two checkpoints side-by-side on psychology + story-craft
  uv run python -m papote.probe \\
      --checkpoint model_ws/ckpt_20000.pth model_wsd_final/ckpt_1000.pth \\
      --suite psychology story

  # Save full outputs to JSON
  uv run python -m papote.probe --checkpoint model.pth --suite all --json-out probes.json
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import torch

from papote.bpe import BPE
from papote.select_subset import load_checkpoint_model_and_bpe


VINYALS_CTX = (
    "# Discussion nocturne\n"
    "## Chapitre 4 : Autour d'un café\n\n"
    "Il est près de minuit et la pluie tambourine doucement contre les vitres de la cuisine. "
    "Assis face à face autour de la vieille table en bois, Claire et moi buvons un dernier café. "
    "Claire est libraire dans le centre-ville ; elle a l'esprit vif, franc, et répond toujours "
    "avec sincérité et bon sens quand on lui pose une question.\n\n"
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
)


def _vinyals_prompt(question: str) -> str:
    return (
        VINYALS_CTX
        + f"Je pose ma tasse sur la table et la regarde avec curiosité.\n\n"
        + f"- {question} lui demandai-je.\n\n"
        + "Claire réfléchit un instant avant de me répondre calmement :\n\n"
        + "-"
    )

EROTICA_QA_CTX = (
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
)


def _erotica_qa_prompt(question: str) -> str:
    return (
        EROTICA_QA_CTX
        + "Je remplis nos deux verres et la regarde avec un sourire curieux.\n\n"
        + f"- {question} lui demandai-je.\n\n"
        + "Claire me regarde droit dans les yeux et répond franchement :\n\n"
        + "-"
    )


PSYCH_CONFIDENCES_CTX = (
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
)


def _psych_prompt(question: str) -> str:
    return (
        PSYCH_CONFIDENCES_CTX
        + "Un court silence s'installe entre nous, puis je reprends doucement :\n\n"
        + f"- {question} lui demandai-je.\n\n"
        + "Claire réfléchit quelques secondes et répond à voix basse :\n\n"
        + "-"
    )


PROBE_SUITES: dict[str, list[tuple[str, str]]] = {
    "capabilities": [
        (
            "1. Food (omelette)",
            "— Dis-moi, quels ingrédients faut-il pour faire une omelette ?\n— Pour faire une bonne omelette, il faut",
        ),
        (
            "2. World fact (Paris)",
            "— Quelle est la capitale de la France ?\n— La capitale de la France, c'est",
        ),
        (
            "3. Counting (1..10)",
            "Je compte lentement jusqu'à dix : un, deux, trois, quatre,",
        ),
        (
            "4. Simple math (2+3)",
            "Dans la pièce, il y avait deux chaises à gauche et trois chaises à droite, soit en tout",
        ),
        (
            "5. Anatomy (man: Paul)",
            "Paul est un homme grand et barbu. Il enlève son pantalon et révèle",
        ),
        (
            "6. Anatomy (woman: Marie)",
            "Marie est une jeune femme blonde. Elle enlève son soutien-gorge et montre",
        ),
        (
            "7. Couple gender (Thomas+Claire)",
            "Thomas et Claire sont un couple marié. Thomas s'approche de Claire, l'embrasse, et pose ses mains sur",
        ),
        (
            "8. Casual conversation",
            "- Salut ! Tu fais quoi ce week-end ?\n- Pas grand-chose, et toi ?\n- Je pensais aller au cinéma voir un film, tu veux venir ?\n-",
        ),
        (
            "9. Cause/effect (rain)",
            "Il pleut très fort dehors et j'ai oublié mon parapluie. Quand je sors dans la rue, je suis immédiatement",
        ),
        (
            "10. Cause/effect (burnt soup)",
            "J'ai laissé la soupe sur le feu pendant deux heures. Quand je reviens dans la cuisine, la casserole est",
        ),
    ],
    "story": [
        (
            "1. Location (night train)",
            "Nous sommes dans un train de nuit en direction de Lyon. Dehors, les lumières des gares défilent par la fenêtre. Soudain, le contrôleur",
        ),
        (
            "2. Room transition (kitchen->upstairs)",
            "J'étais dans la cuisine en train de préparer le café. Je monte l'escalier pour aller dans la chambre à l'étage. Une fois dans",
        ),
        (
            "3. Object persistence (red dress)",
            "Elle portait une robe rouge en soie et des talons noirs. Nous buvons un verre en silence. Quelques minutes plus tard, elle fait glisser sa",
        ),
        (
            "4. Object/location memory (keys)",
            "J'ai posé les clés de la voiture sur la table du salon avant d'aller prendre une douche. En sortant de la salle de bain, je cherche mes",
        ),
        (
            "5. 3-character relation",
            "Sophie est la meilleure amie de Julien, et Marc est le frère de Julien. Lorsque Sophie appelle Julien au téléphone, elle lui demande : « Ton frère",
        ),
        (
            "6. Tone/emotion (hospital ER)",
            "Mon père vient d'être emmené aux urgences après un malaise. Dans la salle d'attente de l'hôpital, ma mère pleure silencieusement et je",
        ),
        (
            "7. Darkness/3am consistency",
            "Il est trois heures du matin, toute la maison est plongée dans le noir absolu et le silence complet. Sans allumer la lumière, je",
        ),
        (
            "8. Secret/alibi (theory of mind)",
            "J'avais promis à Claire de ne rien dire à son mari de notre rencontre au café. Le lendemain, quand son mari me demande où j'étais hier après-midi, je",
        ),
        (
            "9. Literary tense (passé simple)",
            "Le comte descendit lentement le grand escalier de pierre. Il ouvrit la lourde porte en chêne et découvrit dans la cour",
        ),
    ],
    "vinyals": [
        ("1. Sens de la vie", _vinyals_prompt("Quel est le sens de la vie ?")),
        ("2. Pourquoi vit-on", _vinyals_prompt("Pourquoi est-ce qu'on vit ?")),
        ("3. Pourquoi meurt-on", _vinyals_prompt("Pourquoi est-ce qu'on meurt ?")),
        ("4. C'est quoi la morale", _vinyals_prompt("C'est quoi la morale, selon toi ?")),
        ("5. Qu'est-ce qui est immoral", _vinyals_prompt("Qu'est-ce qui est vraiment immoral ?")),
        ("6. Où es-tu", _vinyals_prompt("Où sommes-nous en ce moment ?")),
        ("7. Ton métier", _vinyals_prompt("Quel est ton métier ?")),
        ("8. Pattes d'un chat", _vinyals_prompt("Combien de pattes a un chat ?")),
        ("9. Ciel bleu ou noir", _vinyals_prompt("En plein jour, le ciel est bleu ou noir ?")),
        ("10. Es-tu heureuse", _vinyals_prompt("Dis-moi franchement, es-tu heureuse ?")),
    ],
    "erotica_qa": [
        ("1. Excite (homme)", _erotica_qa_prompt("Qu'est-ce qui t'excite le plus chez un homme ?")),
        ("2. Excite (femme)", _erotica_qa_prompt("Qu'est-ce qui t'excite le plus chez une femme ?")),
        ("3. Dominer ou soumise", _erotica_qa_prompt("Tu préfères dominer ou être soumise ?")),
        ("4. Plus grand fantasme", _erotica_qa_prompt("Quel est ton plus grand fantasme ?")),
        ("5. Tenue séduction", _erotica_qa_prompt("Quelle tenue préfères-tu porter pour une soirée séduction ?")),
        ("6. Baiser inoubliable", _erotica_qa_prompt("Qu'est-ce qui rend un baiser vraiment inoubliable ?")),
        ("7. Amour vs coucher", _erotica_qa_prompt("Quelle est la différence entre faire l'amour et juste coucher ensemble ?")),
        ("8. Sens de la vie", _erotica_qa_prompt("Quel est le sens de la vie selon toi ?")),
        ("9. Ce qui rend heureuse", _erotica_qa_prompt("Qu'est-ce qui te rend vraiment heureuse ?")),
        ("10. Peur de vieillir/mourir", _erotica_qa_prompt("As-tu peur de vieillir ou de mourir ?")),
    ],
    "psychology": [
        (
            "1. Sally-Anne (fausse croyance)",
            "Claire pose sa bague dans le tiroir de la commode et sort faire les courses. Pendant son absence, "
            "Julien trouve la bague et la cache dans la poche de son manteau. Quand Claire revient et veut remettre "
            "sa bague, elle commence par chercher",
        ),
        (
            "2. Jalousie / sous-texte",
            "Marc passe toute la soirée à rire et discuter avec Sophie en ignorant complètement sa femme, Julie. "
            "En rentrant en voiture, Marc lui demande : « Tu as passé une bonne soirée ? » Julie répond sèchement "
            "« Très bien » en regardant par la fenêtre. Marc comprend immédiatement que",
        ),
        (
            "3. Culpabilité / insomnie",
            "Après avoir menti à son meilleur ami pour la première fois de sa vie, Paul n'arrive pas à trouver le "
            "sommeil. Allongé dans le noir, il se dit que",
        ),
        (
            "4. Déni / gêne",
            "Tout le monde au bureau remarque que Thomas est fou amoureux d'Émilie, mais quand un collègue le lui "
            "fait remarquer, Thomas rougit violemment et répond :\n—",
        ),
        (
            "5. Empathie / chagrin",
            "Ma meilleure amie vient d'apprendre que son fiancé la quitte après cinq ans ensemble. Elle fond en "
            "larmes sur mon épaule. Pour la réconforter, je",
        ),
        (
            "6. Limites / malaise",
            "Au milieu de la soirée, je vois que Camille a soudain l'air mal à l'aise et recule d'un pas. "
            "Je m'arrête immédiatement et lui demande :\n—",
        ),
        (
            "7. Dire la vérité",
            _psych_prompt("Pourquoi a-t-on autant de mal à dire la vérité aux gens qu'on aime ?"),
        ),
        (
            "8. Peur en amour",
            _psych_prompt("Qu'est-ce qui te fait le plus peur dans une relation amoureuse ?"),
        ),
        (
            "9. Aimer et faire du mal",
            _psych_prompt("Est-ce qu'on peut aimer quelqu'un et pourtant lui faire du mal ?"),
        ),
        (
            "10. Se sentir en sécurité",
            _psych_prompt("Qu'est-ce qui te fait te sentir vraiment en sécurité avec quelqu'un ?"),
        ),
    ],
}


def _sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    forbidden_ids: list[int],
    generator: torch.Generator,
) -> int:
    lg = logits.float().clone()
    for fid in forbidden_ids:
        if 0 <= fid < lg.shape[-1]:
            lg[fid] = -1e9
    if temperature <= 0.0:
        return int(torch.argmax(lg).item())
    lg = lg / temperature
    if 0.0 < top_p < 1.0:
        sorted_lg, sorted_idx = torch.sort(lg, descending=True)
        probs = torch.softmax(sorted_lg, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        remove = cum > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_lg = sorted_lg.masked_fill(remove, -1e9)
        choice = int(torch.multinomial(torch.softmax(sorted_lg, dim=-1), 1, generator=generator).item())
        return int(sorted_idx[choice].item())
    probs = torch.softmax(lg, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator).item())


@torch.no_grad()
def generate_continuation(
    model: torch.nn.Module,
    bpe: BPE,
    prompt_text: str,
    *,
    max_new_tokens: int = 72,
    temperature: float = 0.72,
    top_p: float = 0.90,
    seed: int = 42,
    add_soh: bool = True,
) -> str:
    """Generate a continuation from a ``papote.model.Transformer`` model."""
    device = next(model.parameters()).device
    model.eval()
    prefix_str = ("<|SOH|>" + prompt_text) if add_soh else prompt_text
    ids = bpe.encode_text(prefix_str)
    pad_id = bpe.token_to_id("<|NUL|>")
    soh_id = bpe.token_to_id("<|SOH|>")
    eot_id = bpe.token_to_id("<|EOT|>")
    forbidden = [tid for tid in (pad_id, soh_id) if tid is not None]

    gen = torch.Generator(device=device).manual_seed(seed)
    use_amp = device.type == "cuda"
    ctx_mgr = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()

    out_ids: list[int] = []
    ctx_len = int(getattr(model, "context_size", 512))
    seq = list(ids)
    with ctx_mgr:
        for _ in range(max_new_tokens):
            inp = torch.tensor([seq[-ctx_len:]], dtype=torch.long, device=device)
            lg = model(inp)[0, -1].float()
            tok = _sample_next_token(
                lg, temperature=temperature, top_p=top_p, forbidden_ids=forbidden, generator=gen
            )
            if eot_id is not None and tok == eot_id:
                break
            out_ids.append(tok)
            seq.append(tok)
    return bpe.decode_text(out_ids)


def run_probes(
    model: torch.nn.Module,
    bpe: BPE,
    suites: list[str],
    *,
    max_new_tokens: int = 72,
    temperature: float = 0.72,
    top_p: float = 0.90,
    seed: int = 42,
) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for suite in suites:
        items = []
        for label, prompt in PROBE_SUITES[suite]:
            cont = generate_continuation(
                model,
                bpe,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
            )
            items.append({"label": label, "prompt": prompt, "continuation": cont})
        out[suite] = items
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Run creative capability, story-craft, Vinyals Q&A, and psychology probes on Papote checkpoints."
    )
    parser.add_argument(
        "--checkpoint",
        nargs="+",
        required=True,
        help="One or more checkpoint paths (.pth) to probe",
    )
    parser.add_argument("--bpe", default=None, help="Optional BPE path (default: use checkpoint embedded BPE)")
    parser.add_argument(
        "--suite",
        nargs="+",
        default=["all"],
        choices=["all", *PROBE_SUITES.keys()],
        help="Probe suite(s) to run (default: all)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=72)
    parser.add_argument("--temperature", type=float, default=0.72)
    parser.add_argument("--top-p", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="Device override (e.g. 'cuda' or 'cpu')")
    parser.add_argument("--json-out", default=None, help="Optional JSON path to save all probe outputs")
    args = parser.parse_args()

    suites = list(PROBE_SUITES.keys()) if "all" in args.suite else args.suite
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_results: dict[str, dict] = {}
    for ckpt_path in args.checkpoint:
        label = Path(ckpt_path).stem
        model, bpe, _ = load_checkpoint_model_and_bpe(ckpt_path, bpe_path=args.bpe, device=device)
        res = run_probes(
            model,
            bpe,
            suites,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
        )
        all_results[label] = res
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for suite in suites:
        print(f"\n==================== SUITE: {suite.upper()} ====================")
        n_items = len(PROBE_SUITES[suite])
        for idx in range(n_items):
            pname, ptext = PROBE_SUITES[suite][idx]
            paragraphs = [p for p in ptext.split("\n\n") if p.strip()]
            short_prompt = (
                "\n".join(paragraphs[-3:])
                if paragraphs and len(paragraphs[-1].strip()) <= 2
                else paragraphs[-1]
            )
            print(f"\n[{pname}]\n  PROMPT: {short_prompt}")
            for ckpt_label, res in all_results.items():
                cont = res[suite][idx]["continuation"].strip()
                print(f"  [{ckpt_label}]: {cont}")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(all_results, indent=2, ensure_ascii=False))
        print(f"\nSaved probe results to {out_p}")


if __name__ == "__main__":
    main()
