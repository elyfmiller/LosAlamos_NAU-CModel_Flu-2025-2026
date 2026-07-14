"""
Assemble the combined FluSight grant-proposal report (PDF):
pipeline workflow + model context + UQ forecast + MCMC diagnostics, with the
five figures embedded.  Output: proposal_figures/FluSight_Forecasting_Report.pdf

Run:  ./.venv/bin/python scripts/build_report.py

Note: ReportLab's built-in fonts lack Greek/Unicode-subscript glyphs, so body
text spells out Greek (gamma, beta) and uses <sub>/<super> markup for Latin
subscripts.  The figures themselves (matplotlib) render the proper symbols.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import PROJECT_ROOT

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                Table, TableStyle, PageBreak, XPreformatted,
                                HRFlowable, KeepTogether)

FIG = os.path.join(PROJECT_ROOT, "proposal_figures")
OUT = os.path.join(FIG, "FluSight_Forecasting_Report.pdf")
NAVY = colors.HexColor("#0b3d91")
GREY = colors.HexColor("#555555")

MARGIN = 0.8 * inch
PAGE_W = letter[0]
CONTENT_W = PAGE_W - 2 * MARGIN          # ~6.9 in


# --------------------------------------------------------------------------- #
#  Pipeline diagram (matplotlib -> PNG, embedded in the PDF)
# --------------------------------------------------------------------------- #
def make_pipeline_diagram(path):
    # Short single-word labels -- full detail is in the numbered list below.
    steps = [("1", "Get data"), ("2", "Parse"), ("3", "Configure"),
             ("4", "Run"), ("5", "Process"), ("6", "Submit")]
    n = len(steps)
    bw = 0.72                                   # box width within each unit step
    by0, by1 = 0.14, 0.86                       # box bottom / top
    # Fixed axes (no tight-crop) so on-page scale and fonts are predictable.
    fig = plt.figure(figsize=(8.6, 1.32))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0]); ax.axis("off")
    ax.set_xlim(-0.10, n + 0.10); ax.set_ylim(0, 1)
    for i, (num, title) in enumerate(steps):
        x0 = i + (1 - bw) / 2.0                 # box left edge
        xc = i + 0.5
        ax.add_patch(FancyBboxPatch(
            (x0, by0), bw, by1 - by0,
            boxstyle="round,pad=0.010,rounding_size=0.025",
            fc="#eaf1fb", ec="#0b3d91", lw=1.8))
        ax.text(xc, 0.60, num, ha="center", va="center", fontsize=20,
                fontweight="bold", color="#0b3d91")
        ax.text(xc, 0.36, title, ha="center", va="center", fontsize=12.5,
                fontweight="bold", color="#1a1a1a")
        if i < n - 1:                           # arrow fully inside the gap
            x_tail = x0 + bw + 0.05
            x_head = (i + 1) + (1 - bw) / 2.0 - 0.05
            ax.annotate("", xy=(x_head, 0.50), xytext=(x_tail, 0.50),
                        arrowprops=dict(arrowstyle="-|>", color="#0b3d91",
                                        lw=2.2, mutation_scale=15,
                                        shrinkA=0, shrinkB=0))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def scaled_image(path, width):
    iw, ih = ImageReader(path).getSize()
    return Image(path, width=width, height=width * ih / iw)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(MARGIN, 0.5 * inch,
                      "LANL / NAU - CModel  |  CDC FluSight influenza forecasting")
    canvas.drawRightString(PAGE_W - MARGIN, 0.5 * inch, f"Page {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#cccccc"))
    canvas.line(MARGIN, 0.68 * inch, PAGE_W - MARGIN, 0.68 * inch)
    canvas.restoreState()


# --------------------------------------------------------------------------- #
#  Build
# --------------------------------------------------------------------------- #
def build():
    diagram = os.path.join(FIG, "pipeline_diagram.png")
    make_pipeline_diagram(diagram)

    ss = getSampleStyleSheet()
    title = ParagraphStyle("title", parent=ss["Title"], textColor=NAVY,
                           fontSize=19, leading=23, spaceAfter=2)
    subtitle = ParagraphStyle("subtitle", parent=ss["Normal"], fontSize=11,
                              textColor=GREY, alignment=TA_CENTER, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=NAVY,
                        fontSize=13.5, spaceBefore=14, spaceAfter=5)
    body = ParagraphStyle("body", parent=ss["Normal"], fontSize=10.5,
                          leading=15, alignment=TA_JUSTIFY, spaceAfter=6)
    caption = ParagraphStyle("caption", parent=ss["Normal"], fontSize=9,
                             leading=12.5, textColor=GREY, spaceBefore=4,
                             spaceAfter=10)
    code = ParagraphStyle("code", parent=ss["Code"], fontSize=9, leading=12,
                          textColor=colors.HexColor("#222222"),
                          backColor=colors.HexColor("#f4f6f9"),
                          borderPadding=8, leftIndent=4, spaceBefore=2,
                          spaceAfter=8)
    cell = ParagraphStyle("cell", parent=ss["Normal"], fontSize=9.5, leading=12)
    cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")

    S = []

    # ---- Title block ----
    S.append(Paragraph("Probabilistic Influenza Hospitalization Forecasting", title))
    S.append(Paragraph("Operational Pipeline and Uncertainty Quantification for "
                       "the CDC FluSight Challenge", subtitle))
    S.append(Paragraph("Los Alamos National Laboratory / Northern Arizona "
                       "University &mdash; \"LosAlamos_NAU-CModel_Flu\"", subtitle))
    S.append(Spacer(1, 6))
    S.append(HRFlowable(width="100%", thickness=1.1, color=NAVY,
                        spaceBefore=2, spaceAfter=10))

    # ---- Overview ----
    S.append(Paragraph("Overview", h2))
    S.append(Paragraph(
        "Each week of the influenza season we produce calibrated, fully "
        "probabilistic forecasts of incident influenza hospital admissions for "
        "every FluSight reporting jurisdiction (50 states, the District of "
        "Columbia, Puerto Rico, and a national total). Each jurisdiction is "
        "calibrated independently by Bayesian inference over a mechanistic "
        "transmission model, yielding a full posterior distribution and a "
        "principled quantification of forecast uncertainty. This report describes "
        "the operational pipeline (data to submission) and presents the model, "
        "the forecast, and the supporting MCMC diagnostics, using a verified "
        "Virginia forecast as the worked example.", body))

    # ---- Model ----
    S.append(Paragraph("1. The forecasting model", h2))
    S.append(Paragraph(
        "Each jurisdiction is represented by a susceptible-infectious-removed "
        "(SIR) compartmental model with a two-phase, time-varying transmission "
        "rate beta(t), integrated as ordinary differential equations in "
        "BioNetGen. Weekly incident hospitalizations are modeled as proportional "
        "to incidence and linked to the surveillance counts through a "
        "negative-binomial observation model with dispersion r, so that forecast "
        "prediction intervals reflect both parameter uncertainty and observation "
        "noise. Seven parameters are estimated per jurisdiction (Table 1).", body))
    S.append(XPreformatted(
        "dS/dt = - beta(t) * S * I\n"
        "dI/dt = + beta(t) * S * I - gamma * I\n"
        "dR/dt = + gamma * I\n"
        "\n"
        "beta(t) = 0    for  t < t0            (pre-season)\n"
        "        = b0   for  t0 <= t < t0 + t1 (phase 1)\n"
        "        = b1   for  t >= t0 + t1      (phase 2)\n"
        "\n"
        "H_weekly(t) = beta(t) * S * I * mult * scaled", code))

    rows = [[Paragraph("Parameter", cellb), Paragraph("Meaning", cellb),
             Paragraph("Prior range", cellb)]]
    for p, meaning, pr in [
        ("b<sub>0</sub>", "transmission rate, phase 1", "[0.05, 2.0]"),
        ("b<sub>1</sub>", "transmission rate, phase 2", "[0.05, 2.0]"),
        ("t<sub>0</sub>", "epidemic onset offset (weeks)", "[0, 7]"),
        ("t<sub>1</sub>", "duration of phase 1 (weeks)", "[8, 22]"),
        ("gamma", "recovery / removal rate", "[0.01, 1.2]"),
        ("mult", "incidence-to-admissions scaling", "[7000, 12000]*"),
        ("r", "negative-binomial dispersion", "[20, 4000]"),
    ]:
        rows.append([Paragraph(p, cell), Paragraph(meaning, cell),
                     Paragraph(pr, cell)])
    tbl = Table(rows, colWidths=[1.3 * inch, 3.7 * inch, 1.9 * inch])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#eef3fb")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    S.append(tbl)
    S.append(Paragraph("Table 1. Free parameters and their uniform prior ranges "
                       "(Virginia run). *The mult range is set per jurisdiction, "
                       "scaled to local case magnitude; priors are narrowed "
                       "week-to-week by warm-starting.", caption))

    # ---- Pipeline ----
    S.append(Paragraph("2. Weekly pipeline", h2))
    S.append(Paragraph(
        "The pipeline runs end to end on a weekly cadence. The six stages below "
        "take the week's surveillance file through to a submitted forecast; each "
        "stage is a version-controlled script in <font face='Courier'>scripts/"
        "</font>.", body))
    S.append(Spacer(1, 2))
    S.append(scaled_image(diagram, CONTENT_W))
    S.append(Spacer(1, 8))
    for n, txt in [
        ("1. Get the target data",
         "Download the latest weekly hospitalization target from the FluSight "
         "forecast-hub GitHub repository to <font face='Courier'>current_job/"
         "&lt;date&gt;_Hdata.csv</font>. This single file (Total Influenza "
         "Admissions by Week Ending Date, per jurisdiction) drives the run."),
        ("2. Parse into experiment files  (110624_exp_generator_v2.py)",
         "For each jurisdiction, filter the series to the current season, "
         "re-index the weekly observations to integer model time steps, and write "
         "a PyBNF experiment file <font face='Courier'>exp_files/&lt;State&gt;_"
         "flu.exp</font>. A national aggregate (USA_flu.exp) is produced by "
         "summation."),
        ("3. Configure and set up the runs  (110624_everything.py)",
         "In one pass, prepare every jurisdiction's run: warm-start the parameters "
         "from the previous week's best fit (starting_params); update the "
         "algorithm/run keys in each .conf; and set the simulation time steps so "
         "the integration window extends four weeks beyond the last observation "
         "(the 4-week forecast horizon)."),
        ("4. Run the forecast job pool  (110624_paralell.py)",
         "Enumerate the per-jurisdiction .conf files and dispatch pybnf runs "
         "across available CPU cores, launching the next jurisdiction as soon as a "
         "core frees up, until all ~53 are calibrated. Each run writes its results "
         "(including posterior-predictive trajectories) to current_job/results/"
         "&lt;State&gt;/."),
        ("5. Post-process to hub format  (PyBNF_to_CDC_121524.py)",
         "For each jurisdiction, read the posterior-predictive trajectories, take "
         "the four forecast weeks (horizons 0-3), and compute the 23 required "
         "quantiles (0.01 to 0.99). Map names to FIPS codes, add the national "
         "aggregate, and write the hub-formatted file "
         "&lt;reference_date&gt;-LosAlamos_NAU-CModel_Flu.csv."),
        ("6. Submit",
         "Open a pull request against the FluSight forecast-hub repository with "
         "the week's forecast CSV. Once merged, the submission is complete."),
    ]:
        S.append(Paragraph(n, ParagraphStyle("step", parent=body,
                 fontName="Helvetica-Bold", spaceAfter=1, alignment=0)))
        S.append(Paragraph(txt, body))

    # ---- Forecast / UQ ----
    S.append(PageBreak())
    S.append(Paragraph("3. Real-time forecast and verification", h2))
    S.append(Paragraph(
        "Each week the calibrated model is integrated four weeks beyond the last "
        "observation; the 24,000 posterior draws yield a posterior-predictive "
        "distribution summarized as nested prediction intervals. Figure 1 shows the "
        "Virginia forecast issued 2026-01-24. Having tracked the December-January "
        "epidemic, the model's 4-week-ahead forecast of the post-peak decline was "
        "subsequently verified: all four target weeks fell within the 95% "
        "prediction interval. The later-observed admissions (withheld at forecast "
        "time) are overlaid as stars for verification.", body))
    S.append(KeepTogether([
        scaled_image(os.path.join(FIG, "Virginia_UQ_forecast.png"), CONTENT_W),
        Paragraph("Figure 1. Virginia real-time 4-week forecast, issued "
                  "2026-01-24. Nested 50/80/90/95% prediction intervals (parameter "
                  "+ observation uncertainty) with the posterior median and the "
                  "data available at forecast time; red stars are the "
                  "later-observed admissions (verification), all within the 95% "
                  "interval.", caption)]))

    # ---- Diagnostics ----
    S.append(Paragraph("4. MCMC diagnostics", h2))
    S.append(Paragraph(
        "Each forecast is delivered with a standard suite of MCMC diagnostics that "
        "establish the statistical reliability of the posterior. Parameters are "
        "calibrated by adaptive-Metropolis MCMC (PyBNF): 27,000 iterations, 3,000 "
        "discarded as burn-in/adaptive, 24,000 retained. Because runs are "
        "warm-started at the previous week's solution, the chain is stationary "
        "essentially from the first retained sample.", body))
    S.append(KeepTogether([
        scaled_image(os.path.join(FIG, "Virginia_trace.png"), CONTENT_W),
        Paragraph("Figure 2. MCMC trace plots for the seven parameters and the "
                  "log-posterior (after burn-in). Stable, well-mixed traces "
                  "centered on their medians (95% credible band shaded) indicate a "
                  "stationary chain.", caption)]))
    S.append(KeepTogether([
        scaled_image(os.path.join(FIG, "Virginia_convergence.png"), CONTENT_W),
        Paragraph("Figure 3. Convergence diagnostics: (a) full-chain log-posterior "
                  "with the discarded burn-in/adaptive region shaded and the MAP "
                  "sample marked; (b) running mean of the log-posterior; (c) "
                  "per-parameter autocorrelation; (d) effective sample size.",
                  caption)]))
    S.append(KeepTogether([
        scaled_image(os.path.join(FIG, "Virginia_posterior.png"), CONTENT_W),
        Paragraph("Figure 4. Marginal posterior distributions with posterior "
                  "median, 95% credible interval, maximum-likelihood estimate, and "
                  "prior bounds. Transmission and timing parameters (b0, b1, t1) "
                  "are sharply identified; mult and r settle near their (per-state, "
                  "warm-started) prior bounds.", caption)]))
    S.append(KeepTogether([
        scaled_image(os.path.join(FIG, "Virginia_corner.png"), 5.7 * inch),
        Paragraph("Figure 5. Joint posterior (corner plot). Lower triangle: "
                  "pairwise density with the median (red); diagonal: marginal "
                  "posteriors; upper triangle: Pearson correlations. The "
                  "near-collinear b0, b1, and gamma (|correlation| ~ 0.97-1.0) "
                  "reflect the reproduction-number combination R = beta/gamma the "
                  "data constrain most directly.", caption)]))

    # ---- Notes ----
    notes = [Paragraph("5. Notes and limitations", h2)]
    for t in [
        "<b>Forecast skill.</b> The Virginia 4-week forecast verified with all "
        "four target weeks inside the 95% prediction interval (Figure 1). Across "
        "jurisdictions the model forecasts the post-peak decline more reliably "
        "than sharp upswings, which it tends to lag; atypical multi-wave seasons "
        "are the hardest case and motivate richer transmission structures.",
        "<b>Parameter identifiability.</b> The transmission and recovery "
        "parameters are strongly correlated - b0, b1, and gamma are near-collinear "
        "(Figure 5) - because the data constrain the reproduction-number "
        "combination R = beta/gamma most directly. The scaling (mult) and "
        "dispersion (r) settle near their warm-started prior bounds. "
        "Reparameterizing in terms of R is a natural refinement.",
        "<b>Reproducibility.</b> The entire weekly pipeline - ingestion, "
        "configuration, inference, post-processing, and figure generation - is "
        "scripted and version-controlled, and each forecast ships with the "
        "diagnostics needed to audit its reliability.",
    ]:
        notes.append(Paragraph(t, body))
    S.append(KeepTogether(notes))

    SimpleDocTemplate(
        OUT, pagesize=letter, leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=0.7 * inch, bottomMargin=0.85 * inch,
        title="FluSight Forecasting Report - LANL/NAU CModel",
        author="LANL / NAU CModel").build(S, onFirstPage=footer,
                                          onLaterPages=footer)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
