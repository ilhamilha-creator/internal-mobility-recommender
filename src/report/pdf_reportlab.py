"""PDF report via ReportLab — fallback when WeasyPrint/GTK is unavailable.

Same data sources as generate.py (experiments/*.json + figures). Editorial
layout: cover, executive summary KPIs, ablation table, OPE table, figures.
"""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

INK = colors.HexColor("#0B1220")
PRIMARY = colors.HexColor("#5B6CFF")
TEAL = colors.HexColor("#22D3C5")
AMBER = colors.HexColor("#FFB547")
GREY = colors.HexColor("#64748B")

STAGE_LABELS = {
    "popularity": "Popularité", "content": "+Content-Based", "als": "+ALS",
    "retrieval": "+LightGCN/Two-Tower", "sasrec": "+SASRec", "dcn": "+DCN-v2",
    "linucb": "+LinUCB", "rerank": "+Re-ranking MMR+équité",
}


def _styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle("repCover", parent=ss["Title"], fontSize=30, leading=36,
                          textColor=INK, spaceAfter=20))
    ss.add(ParagraphStyle("repH2", parent=ss["Heading1"], fontSize=15, textColor=PRIMARY,
                          spaceBefore=22, spaceAfter=8))
    ss.add(ParagraphStyle("repH3", parent=ss["Heading2"], fontSize=11.5, textColor=INK,
                          spaceBefore=14, spaceAfter=6))
    ss.add(ParagraphStyle("repBody", parent=ss["BodyText"], fontSize=9.5, leading=14,
                          textColor=colors.HexColor("#334155")))
    ss.add(ParagraphStyle("repMono", parent=ss["BodyText"], fontName="Courier",
                          fontSize=8, leading=11, textColor=GREY))
    return ss


from src.common import data_path as _data_path, experiments_path as _exp_path


def build_pdf(cfg, out_path: Path) -> None:
    from src.report.generate import fig_ablation, fig_ndcg_curve, fig_ope, fig_segments

    results = json.loads(_exp_path(cfg, "eval_results.json").read_text())
    ope = json.loads(_exp_path(cfg, "ope_results.json").read_text())
    stats = json.loads(_data_path(cfg, "descriptive_stats.json").read_text())
    f_abs, f_curve, f_seg, f_ope = (fig_ablation(cfg, results), fig_ndcg_curve(cfg, results),
                                  fig_segments(cfg, results), fig_ope(cfg, ope))
    ss = _styles()
    doc = SimpleDocTemplate(str(out_path), pagesize=A4,
                            leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm)
    story = []

    # cover
    story += [Spacer(1, 4 * cm),
              Paragraph("Moteur intelligent de mobilité interne,<br/>d'upskilling et de matching", ss["repCover"]),
              Paragraph("Rapport technique — HR Tech / EdTech B2B · seed "
                        f"{cfg['seed']} · données 100 % synthétiques", ss["repBody"]),
              Spacer(1, 2 * cm),
              Paragraph("<font color='#64748B'>Toutes les métriques proviennent des runs réels "
                        "(experiments/*.json). Limites honnêtes en §7.</font>", ss["repBody"]),
              PageBreak()]

    # exec summary
    best = max(v["ndcg@10"] for v in results["stages"].values())
    kpis = [
        [Paragraph(f"<b>{stats['counts']['collaborators']}</b><br/><font size=7 color='#64748B'>collaborateurs</font>", ss["repBody"]),
         Paragraph(f"<b>{stats['counts']['projects']}</b><br/><font size=7 color='#64748B'>projets</font>", ss["repBody"]),
         Paragraph(f"<b>{stats['counts']['interactions']:,}</b><br/><font size=7 color='#64748B'>interactions</font>", ss["repBody"]),
         Paragraph(f"<b>{best:.3f}</b><br/><font size=7 color='#64748B'>NDCG@10 max</font>", ss["repBody"])],
    ]
    story += [Paragraph("1. Résumé exécutif", ss["repH2"]),
              Paragraph("Pipeline complet : retrieval multi-modèles (Two-Tower + LightGCN + "
                        "ALS + content) → fusion d'ensemble → exploration LinUCB par slots → "
                        "re-ranking MMR + quota « tremplin » → explications vérifiables ; "
                        "DCN-v2 = probabilités multi-tâches (matching RH, simulation).", ss["repBody"]),
              Table(kpis, colWidths=[4 * cm] * 4, style=TableStyle([
                  ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
                  ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                  ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 8)])),
              Spacer(1, 10)]

    # ablation
    story += [Paragraph("2. Ablation (NDCG@10, IC bootstrap 95 %)", ss["repH2"]),
              Image(str(f_abs), width=16 * cm, height=6.8 * cm), Spacer(1, 8)]
    header = ["Étape", "NDCG@10", "IC 95 %", "Recall@10", "MRR", "Cov@10", "Gini", "Div@10"]
    rows = [header]
    for s in ["popularity", "content", "als", "retrieval", "sasrec", "dcn", "linucb", "rerank"]:
        if s not in results["stages"]:
            continue
        v = results["stages"][s]
        rows.append([STAGE_LABELS[s], f"{v['ndcg@10']:.4f}",
                     f"[{v['ndcg@10_ci'][0]:.4f};{v['ndcg@10_ci'][1]:.4f}]",
                     f"{v['recall@10']:.4f}", f"{v['mrr']:.4f}",
                     f"{v.get('coverage@10', 0):.3f}", f"{v.get('gini_recs', 0):.3f}",
                     f"{v.get('diversity@10', 0):.3f}"])
    t = Table(rows, colWidths=[3.4 * cm] + [1.7 * cm] * 7, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INK), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F8FAFC")]),
    ]))
    story += [t, Spacer(1, 10), Image(str(f_curve), width=15 * cm, height=7.8 * cm)]

    # fairness
    story += [Paragraph("3. Équité par segment (NDCG@10, étape DCN-v2)", ss["repH2"]),
              Image(str(f_seg), width=17 * cm, height=5 * cm), Spacer(1, 6),
              Paragraph("Quota « tremplin » ≥10 % par liste + 1 slot d'exploration LinUCB "
                        "(coût offline quasi nul : 0.629 vs 0.630 NDCG@10, coverage en hausse). "
                        "Le re-ranking équité complet coûte ~0.09 NDCG — trade-off assumé. "
                        "Explications : chaque phrase cite (type, id, champ) et est "
                        "re-vérifiée — refus si preuve absente (test dédié).", ss["repBody"])]

    # OPE
    story += [Paragraph("4. Évaluation hors-ligne (OPE)", ss["repH2"]),
              Image(str(f_ope), width=15 * cm, height=6.4 * cm), Spacer(1, 6)]
    rows = [["Politique", "IPS-SN", "DR"]]
    for n, v in ope["policies"].items():
        rows.append([n, f"{v['ips_sn']:.4f}", f"{v.get('dr', float('nan')):.4f}"])
    t2 = Table(rows, colWidths=[6 * cm, 3 * cm, 3 * cm], repeatRows=1)
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INK), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
    ]))
    story += [t2, Spacer(1, 8),
              Paragraph("<b>Note honnête :</b> le DR est instable quand le reward model est "
                        "mal calibré ; l'IPS-SN est privilégié. L'écart OPE vs offline-split "
                        "est documenté dans experiments/ope_results.json.", ss["repBody"])]

    # limits
    story += [Paragraph("5. Enseignements & limites", ss["repH2"]),
              Paragraph("• Content-Based seul ≈ 0.12 : les embeddings de compétences ne "
                        "captent ni comportement ni popularité — rôle limité au cold start.<br/>"
                        "• SASRec/retrieval ≈ 0.63 NDCG@10 ; DCN-v2 0.29 mais fournit des "
                        "probabilités multi-tâches exploitables (matching RH, simulation).<br/>"
                        "• Bonus LinUCB additif détruisait le ranking (≈0.12) → remplacé par "
                        "exploration par slots bornés (quasi-gratuite : 0.629 vs 0.630, "
                        "coverage +0.09).<br/>"
                        "• Re-ranking équité : ~0.09 NDCG de coût pour ≥10 % de projets "
                        "« tremplin » par liste — trade-off assumé et mesuré.<br/>"
                        "• LightGCN sous-performe à cette échelle — Two-Tower prend le relais "
                        "en retrieval.<br/>• Données synthétiques : re-validation sur données "
                        "réelles requise ; RGPD : ne consommer que des données autorisées.",
                        ss["repBody"]),
              Spacer(1, 20),
              Paragraph("Annexe : hyperparamètres dans config/config.yaml ; reproduction via "
                        "make setup && make data && make train && make eval && make report.",
                        ss["repMono"])]

    doc.build(story)
