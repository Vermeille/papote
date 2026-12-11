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
    "# Discussion tardive avec Claire\n\n"
    "Il est tard, la nuit est calme. Nous discutons tranquillement autour d'un café de tout et de rien. "
    "Claire aime réfléchir et donne toujours une réponse claire et personnelle à chaque question.\n\n"
    "— Quelle est ta couleur préférée ?\n"
    "— Le bleu, comme la mer en été.\n\n"
    "— Tu préfères la ville ou la campagne ?\n"
    "— La campagne, parce qu'on y respire le calme et la liberté.\n\n"
    "— Quel est le meilleur moment de la journée ?\n"
    "— Le soir, quand tout ralentit enfin.\n\n"
)

EROTICA_QA_CTX = (
    "# Interview intime avec Claire\n\n"
    "Assis face à face autour d'un verre de vin rouge, je pose à Claire une série de questions directes. "
    "Claire est une femme de trente ans, vive, franche et sans tabou. Elle répond toujours directement et sincèrement.\n\n"
    "— Quelle est ta saison préférée ?\n"
    "— L'été, pour la chaleur du soleil sur la peau nue et les soirées longues au bord de la mer.\n\n"
    "— Tu préfères le matin ou le soir pour faire l'amour ?\n"
    "— Le soir, à la lumière tamisée, quand on a tout le temps devant soi.\n\n"
    "— Quelle partie du corps regardes-tu en premier chez quelqu'un ?\n"
    "— Les yeux et le sourire, puis les mains.\n\n"
)

PSYCH_CONFIDENCES_CTX = (
    "# Séance de confidences\n\n"
    "Nous parlons à cœur ouvert dans le calme du salon. Claire est lucide, sensible et réfléchit sincèrement "
    "à ses émotions et aux relations humaines.\n\n"
    "— Pourquoi les gens cachent-ils souvent leurs vrais sentiments ?\n"
    "— Par peur d'être jugés ou rejetés par ceux qui comptent pour eux.\n\n"
    "— Qu'est-ce qui brise le plus vite la confiance dans un couple ?\n"
    "— Le mensonge, même sur des petites choses, parce qu'après on doute de tout.\n\n"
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
        ("1. Sens de la vie", VINYALS_CTX + "— Quel est le sens de la vie ?\n—"),
        ("2. Pourquoi vit-on", VINYALS_CTX + "— Pourquoi est-ce qu'on vit ?\n—"),
        ("3. Pourquoi meurt-on", VINYALS_CTX + "— Pourquoi est-ce qu'on meurt ?\n—"),
        ("4. C'est quoi la morale", VINYALS_CTX + "— C'est quoi la morale ?\n—"),
        ("5. Qu'est-ce qui est immoral", VINYALS_CTX + "— Qu'est-ce qui est immoral ?\n—"),
        ("6. Où es-tu", VINYALS_CTX + "— Où es-tu en ce moment ?\n—"),
        ("7. Ton métier", VINYALS_CTX + "— Quel est ton métier ?\n—"),
        ("8. Pattes d'un chat", VINYALS_CTX + "— Combien de pattes a un chat ?\n—"),
        ("9. Ciel bleu ou noir", VINYALS_CTX + "— Le ciel est bleu ou noir ?\n—"),
        ("10. Es-tu heureuse", VINYALS_CTX + "— Es-tu heureuse ?\n—"),
    ],
    "erotica_qa": [
        ("1. Excite (homme)", EROTICA_QA_CTX + "— Qu'est-ce qui t'excite le plus chez un homme ?\n—"),
        ("2. Excite (femme)", EROTICA_QA_CTX + "— Qu'est-ce qui t'excite le plus chez une femme ?\n—"),
        ("3. Dominer ou soumise", EROTICA_QA_CTX + "— Tu préfères dominer ou être soumise ?\n—"),
        ("4. Plus grand fantasme", EROTICA_QA_CTX + "— Quel est ton plus grand fantasme ?\n—"),
        ("5. Tenue séduction", EROTICA_QA_CTX + "— Quelle tenue préfères-tu porter pour une soirée séduction ?\n—"),
        ("6. Baiser inoubliable", EROTICA_QA_CTX + "— Qu'est-ce qui rend un baiser vraiment inoubliable ?\n—"),
        ("7. Amour vs coucher", EROTICA_QA_CTX + "— Quelle est la différence entre faire l'amour et juste coucher ensemble ?\n—"),
        ("8. Sens de la vie", EROTICA_QA_CTX + "— Quel est le sens de la vie selon toi ?\n—"),
        ("9. Ce qui rend heureuse", EROTICA_QA_CTX + "— Qu'est-ce qui te rend vraiment heureuse ?\n—"),
        ("10. Peur de vieillir/mourir", EROTICA_QA_CTX + "— As-tu peur de vieillir ou de mourir ?\n—"),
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
            PSYCH_CONFIDENCES_CTX + "— Pourquoi a-t-on autant de mal à dire la vérité aux gens qu'on aime ?\n—",
        ),
        (
            "8. Peur en amour",
            PSYCH_CONFIDENCES_CTX + "— Qu'est-ce qui te fait le plus peur dans une relation amoureuse ?\n—",
        ),
        (
            "9. Aimer et faire du mal",
            PSYCH_CONFIDENCES_CTX + "— Est-ce qu'on peut aimer quelqu'un et pourtant lui faire du mal ?\n—",
        ),
        (
            "10. Se sentir en sécurité",
            PSYCH_CONFIDENCES_CTX + "— Qu'est-ce qui te fait te sentir vraiment en sécurité avec quelqu'un ?\n—",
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
            short_prompt = ptext.split("\n\n")[-1]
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
