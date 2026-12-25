"""Write paper/tables.tex from results/v3, so the paper's tables cannot drift from the scores."""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(f"{HERE}/../results/v3/summary.json"))["models"]
B = json.load(open(f"{HERE}/../results/v3/speaker_bootstrap.json"))["eer"]
ROWS = [("cnn_full", "Baseline CNN"), ("only19", "only19"), ("main", "main"), ("noaug", "noaug"), ("plus", "plus"),
        ("control", "control"), ("modern", "modern (released)")]
SETS = [("InTheWild|clean", "ITW"), ("SONAR|clean", "SONAR"), ("asvspoof2019_eval|clean", "ASV19"),
        ("ASVspoof2021_LA|clean", "ASV21"), ("DFADD|clean", "DFADD"), ("CD-ADD|clean", "CD-ADD")]
COND = [("clean", "Clean"), ("opus16", "Opus"), ("phone", "Phone"), ("noise15", "Noise"), ("opus16_noise15", "Opus+noise")]


def line(m, keys):
    v = [R[m]["test"][k]["eer"] * 100 for k in keys]
    return v, " & ".join(f"{x:.1f}" for x in v)


out = [r"\begin{table*}[t]\centering\small",
       r"\caption{EER (\%) on clean, silence-trimmed test clips; lower is better and 50 is chance. The baseline is the mean of three "
       r"seeds; the other models were trained once. The interval resamples In-the-Wild (ITW) speakers.}\label{tab:steps}",
       r"\begin{tabular}{l" + "r" * len(SETS) + "c}", r"\toprule",
       "Model & " + " & ".join(n for _, n in SETS) + r" & ITW 95\% interval\\\midrule"]
for m, name in ROWS:
    ci = f"{B[m]['ci95'][0] * 100:.1f}--{B[m]['ci95'][1] * 100:.1f}" if m in B else "--"
    out.append(f"{name} & {line(m, [k for k, _ in SETS])[1]} & {ci}" + r"\\")
out += [r"\bottomrule\end{tabular}\end{table*}", "", r"\begin{table}[t]\centering\small\setlength\tabcolsep{4.5pt}",
        r"\caption{EER (\%) on In-the-Wild under simulated channels.}\label{tab:cond}", r"\begin{tabular}{l" + "r" * len(COND) + "}",
        r"\toprule", "Model & " + " & ".join(n for _, n in COND) + r"\\\midrule"]
for m, name in ROWS:
    out.append(f"{name.split(' (')[0]} & {line(m, [f'InTheWild|{c}' for c, _ in COND])[1]}" + r"\\")
out += [r"\bottomrule\end{tabular}\end{table}"]
open(f"{HERE}/tables.tex", "w").write("\n".join(out) + "\n")
