from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================
# 1. RUTAS RAÍZ SEPARADAS Y SALIDAS AISLADAS
# ==============================================================================
DIR_CON_CEROS = Path("results")
DIR_SIN_CEROS = Path("resultados_sin_ceros")

OUT_RESULTS = Path("results/comparacion_ep3")
OUT_IMAGES = Path("images/comparacion_ep3")

OUT_RESULTS.mkdir(parents=True, exist_ok=True)
OUT_IMAGES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

COLOR_BASE = "#64748B"      # Gris pizarra: con_ceros (catálogo completo)
COLOR_ACTIVO = "#0D9488"    # Verde azulado: sin_ceros (catálogo activo > 0)
COLOR_SEC = "#3B82F6"       # Azul: enfoques intermedios
COLOR_REF = "#DC2626"       # Rojo: línea de referencia / azar


def cargar_csv(carpeta_raiz: Path, nombre_archivo: str) -> pd.DataFrame:
    """Busca el CSV únicamente dentro de su carpeta raíz correspondiente."""
    candidatos = [
        p for p in carpeta_raiz.rglob(nombre_archivo)
        if "comparacion_ep3" not in p.parts
    ]
    if not candidatos:
        raise FileNotFoundError(
            f"No se encontró '{nombre_archivo}' dentro de '{carpeta_raiz}/'"
        )
    return pd.read_csv(candidatos[0])


# ==============================================================================
# 2. CARGA DE ARCHIVOS DESDE CADA CARPETA RAÍZ
# ==============================================================================
df_reg_con = cargar_csv(DIR_CON_CEROS, "regression_metrics_con_ceros.csv")
df_reg_sin = cargar_csv(DIR_SIN_CEROS, "regression_metrics_sin_ceros_sin_ceros.csv")

df_buck_con = cargar_csv(DIR_CON_CEROS, "mae_por_bucket_popularidad_con_ceros.csv")
df_buck_sin = cargar_csv(DIR_SIN_CEROS, "mae_por_bucket_popularidad_sin_ceros_sin_ceros.csv")

df_clf_con = cargar_csv(DIR_CON_CEROS, "all_models_metrics_clf.csv")
df_clf_sin = cargar_csv(DIR_SIN_CEROS, "all_models_metrics_clf_sin_ceros.csv")

df_rank_con = cargar_csv(DIR_CON_CEROS, "ranking_top20_clf_con_voting.csv")
df_rank_sin = cargar_csv(DIR_SIN_CEROS, "ranking_top20_clf_con_voting_sin_ceros.csv")
df_enfoques = cargar_csv(DIR_SIN_CEROS, "comparacion_final_enfoques_sin_ceros.csv")

df_etica_con = cargar_csv(DIR_CON_CEROS, "ethical_bias_audit_clf_ampliada.csv")
df_etica_sin = cargar_csv(DIR_SIN_CEROS, "ethical_bias_audit_clf_ampliada_sin_ceros.csv")

df_kproto = cargar_csv(DIR_CON_CEROS, "sensibilidad_gamma_kprototypes.csv")


# ==============================================================================
# 3. EXTRACCIÓN POR NOMBRE Y TABLAS CONSOLIDADAS
# ==============================================================================
rf_reg_c = df_reg_con.loc[df_reg_con["modelo"] == "Random Forest"].iloc[0]
rf_reg_s = df_reg_sin.loc[df_reg_sin["modelo"] == "Random Forest"].iloc[0]

rf_clf_c = df_clf_con.loc[df_clf_con["Modelo"] == "Random Forest"].iloc[0]
rf_clf_s = df_clf_sin.loc[df_clf_sin["Modelo"] == "Random Forest"].iloc[0]

rf_rnk_c = df_rank_con.loc[df_rank_con["Modelo"] == "Random Forest"].iloc[0]
rf_rnk_s = df_rank_sin.loc[df_rank_sin["Modelo"] == "Random Forest"].iloc[0]

enf_reg_c = df_enfoques.loc[df_enfoques["Enfoque"].str.contains("Regresión con_ceros", regex=False)].iloc[0]
enf_reg_s = df_enfoques.loc[df_enfoques["Enfoque"].str.contains("Regresión sin_ceros", regex=False)].iloc[0]
enf_clf_s = df_enfoques.loc[df_enfoques["Enfoque"].str.contains("Clasificación Top 20%", regex=False)].iloc[0]

n_con = int(enf_reg_c["N (Test)"])
n_sin = int(enf_reg_s["N (Test)"])

filas_maestra = [
    ("Regresión: RMSE_CV", rf_reg_c["RMSE_CV"], rf_reg_s["RMSE_CV"], "pts"),
    ("Regresión: RMSE Test", rf_reg_c["RMSE"], rf_reg_s["RMSE"], "pts"),
    ("Regresión: MAE Test", rf_reg_c["MAE"], rf_reg_s["MAE"], "pts"),
    ("Regresión: R2 Test", rf_reg_c["R2_test"] * 100, rf_reg_s["R2_test"] * 100, "% (varianza)"),
    ("Clasificación: AP_CV", rf_clf_c["AP_CV"], rf_clf_s["AP_CV"], "score"),
    ("Clasificación: ROC-AUC", rf_clf_c["ROC-AUC"], rf_clf_s["ROC-AUC"], "score"),
    ("Clasificación: F1-Score", rf_clf_c["F1"], rf_clf_s["F1"], "score"),
    ("Negocio: Lift @ Top 20%", rf_rnk_c["Lift"], rf_rnk_s["Lift"], "x sobre azar"),
    ("Negocio: Precision@20%", rf_rnk_c["Precision@20%"] * 100, rf_rnk_s["Precision@20%"] * 100, "%"),
    ("Negocio: Recall@20%", rf_rnk_c["Recall@20%"] * 100, rf_rnk_s["Recall@20%"] * 100, "%"),
]

df_maestra = pd.DataFrame(filas_maestra, columns=["Metrica", f"Con_Ceros_N{n_con}", f"Sin_Ceros_N{n_sin}", "Unidad"])
df_maestra["Diferencia_Bruta"] = df_maestra[f"Sin_Ceros_N{n_sin}"] - df_maestra[f"Con_Ceros_N{n_con}"]
df_maestra.to_csv(OUT_RESULTS / "tabla_maestra_escenarios.csv", index=False)

df_etica_comp = pd.merge(
    df_etica_con[["macro_genero", "n_canciones", "TPR", "FNR", "tasa_representacion_ranking"]],
    df_etica_sin[["macro_genero", "n_canciones", "TPR", "FNR", "tasa_representacion_ranking"]],
    on="macro_genero",
    suffixes=("_con_ceros", "_sin_ceros"),
)
df_etica_comp["Delta_TPR_pp"] = (df_etica_comp["TPR_sin_ceros"] - df_etica_comp["TPR_con_ceros"]) * 100
df_etica_comp = df_etica_comp.sort_values("TPR_sin_ceros", ascending=True)
df_etica_comp.to_csv(OUT_RESULTS / "tabla_equidad_generos_comparada.csv", index=False)

reporte_path = OUT_RESULTS / "reporte_comparativo_ep3.txt"
with open(reporte_path, "w", encoding="utf-8") as f:
    f.write("=" * 84 + "\n")
    f.write("SÍNTESIS COMPARATIVA EP3: CATÁLOGO COMPLETO (CON_CEROS) VS. ACTIVO (SIN_CEROS)\n")
    f.write(f"Nota metodológica: N_test difiere ({n_con:,} vs {n_sin:,}) al excluir popularity=0;\n")
    f.write("las diferencias brutas reflejan tanto mayor señal como menor varianza del objetivo.\n")
    f.write("=" * 84 + "\n\n")
    f.write(df_maestra.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    f.write("\n\n" + "=" * 84 + "\n")
    f.write("COMPARACIÓN DE ENFOQUES DE PRIORIZACIÓN (TOP 20% DEL CATÁLOGO)\n")
    f.write("=" * 84 + "\n\n")
    f.write(df_enfoques.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    f.write("\n\n" + "=" * 84 + "\n")
    f.write("AUDITORÍA DE EQUIDAD POR MACRO-GÉNERO (TPR: CAPTURA DE HITS REALES)\n")
    f.write("=" * 84 + "\n\n")
    f.write(df_etica_comp.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    f.write("\n")


# ==============================================================================
# 4. GRÁFICOS RIGUROSOS Y NEUTRALES (images/comparacion_ep3/)
# ==============================================================================

# --- GRÁFICO 1: Regresión global y MAE por tramo de popularidad ---
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

metricas_reg = ["RMSE_CV", "RMSE Test", "MAE Test"]
vals_c = [rf_reg_c["RMSE_CV"], rf_reg_c["RMSE"], rf_reg_c["MAE"]]
vals_s = [rf_reg_s["RMSE_CV"], rf_reg_s["RMSE"], rf_reg_s["MAE"]]
x = np.arange(len(metricas_reg))
w = 0.35

r2_c_pct = rf_reg_c["R2_test"] * 100
r2_s_pct = rf_reg_s["R2_test"] * 100
delta_r2_pp = r2_s_pct - r2_c_pct

b1 = axes[0].bar(x - w / 2, vals_c, width=w, label=f"Con Ceros (N={n_con:,})", color=COLOR_BASE)
b2 = axes[0].bar(x + w / 2, vals_s, width=w, label=f"Sin Ceros (N={n_sin:,})", color=COLOR_ACTIVO)
axes[0].set_xticks(x)
axes[0].set_xticklabels(metricas_reg)
axes[0].set_ylabel("Error en puntos de popularidad (0-100)")
axes[0].set_title(f"A. Error Global RF (R² Test: {r2_c_pct:.1f}% → {r2_s_pct:.1f}% | +{delta_r2_pp:.1f} pp)")
axes[0].set_ylim(0, max(vals_c) * 1.22)
axes[0].legend(frameon=False)

for bar in list(b1) + list(b2):
    h = bar.get_height()
    axes[0].annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

tramos_activos = ["(0, 20]", "(20, 40]", "(40, 60]", "(60, 80]", "(80, 100]"]
bc = df_buck_con.loc[df_buck_con["bucket"].isin(tramos_activos)].set_index("bucket").loc[tramos_activos]
bs = df_buck_sin.loc[df_buck_sin["bucket"].isin(tramos_activos)].set_index("bucket").loc[tramos_activos]
xb = np.arange(len(tramos_activos))

b3 = axes[1].bar(xb - w / 2, bc["MAE"], width=w, label=f"Con Ceros (N={n_con:,})", color=COLOR_BASE)
b4 = axes[1].bar(xb + w / 2, bs["MAE"], width=w, label=f"Sin Ceros (N={n_sin:,})", color=COLOR_ACTIVO)
axes[1].set_xticks(xb)
axes[1].set_xticklabels(tramos_activos)
axes[1].set_xlabel("Tramo de Popularidad Real")
axes[1].set_ylabel("MAE (puntos)")
axes[1].set_title("B. MAE por Tramo Activo (baja en >40, leve alza en ≤40)")
axes[1].set_ylim(0, max(bc["MAE"]) * 1.2)
axes[1].legend(frameon=False)

for bar in list(b3) + list(b4):
    h = bar.get_height()
    axes[1].annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                     ha="center", va="bottom", fontsize=8.5)

fig.text(
    0.5, 0.01,
    f"Nota: Los conjuntos de prueba difieren en tamaño (N={n_con:,} vs. N={n_sin:,}) y varianza objetivo; "
    "el delta no es una comparación pareada 1 a 1.",
    ha="center", fontsize=8.5, style="italic", color="#475569"
)
plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.savefig(OUT_IMAGES / "01_comparacion_regresion_y_buckets.png")
plt.close()


# --- GRÁFICO 2: Comparación de Enfoques de Priorización (Top 20%) ---
etapas = [
    f"1. Regresión\nCon Ceros\n(N={n_con:,})",
    f"2. Clasificación\nCon Ceros\n(N={n_con:,})",
    f"3. Regresión\nSin Ceros\n(N={n_sin:,})",
    f"4. Clasificación\nSin Ceros\n(N={n_sin:,})",
]
lifts = [
    float(enf_reg_c["Lift"]),
    float(rf_rnk_c["Lift"]),
    float(enf_reg_s["Lift"]),
    float(enf_clf_s["Lift"]),
]
precs = [
    float(enf_reg_c["Precision@20%"]) * 100,
    float(rf_rnk_c["Precision@20%"]) * 100,
    float(enf_reg_s["Precision@20%"]) * 100,
    float(enf_clf_s["Precision@20%"]) * 100,
]

fig, ax = plt.subplots(figsize=(9.8, 5.0))
colores_etapas = [COLOR_BASE, COLOR_SEC, "#38BDF8", COLOR_ACTIVO]
bars = ax.bar(etapas, lifts, width=0.5, color=colores_etapas)
ax.axhline(1.0, color=COLOR_REF, linestyle="--", linewidth=1.1, label="Línea base aleatoria (Lift = 1.00x)")
ax.set_ylabel("Lift @ Top 20% (multiplicador sobre selección aleatoria)")
ax.set_title("Capacidad de Captura de Hits (Top 20%) según Formulación y Escenario")
ax.set_ylim(0, max(lifts) * 1.24)
ax.legend(frameon=False, loc="upper left")

for bar, p in zip(bars, precs):
    h = bar.get_height()
    ax.annotate(f"{h:.2f}x\n({p:.1f}% prec.)",
                (bar.get_x() + bar.get_width() / 2, h),
                ha="center", va="bottom", fontsize=9.2, fontweight="bold")

plt.tight_layout()
plt.savefig(OUT_IMAGES / "02_comparacion_enfoques_lift.png")
plt.close()


# --- GRÁFICO 3: Auditoría de Equidad por Macro-Género ---
min_delta = df_etica_comp["Delta_TPR_pp"].min()
max_delta = df_etica_comp["Delta_TPR_pp"].max()
min_gen = df_etica_comp.iloc[0]["macro_genero"]
min_tpr = df_etica_comp.iloc[0]["TPR_sin_ceros"] * 100

fig, ax = plt.subplots(figsize=(10.8, 5.8))
y_pos = np.arange(len(df_etica_comp))
h_bar = 0.36

b_ec = ax.barh(y_pos - h_bar / 2, df_etica_comp["TPR_con_ceros"] * 100, height=h_bar,
               label=f"Con Ceros (N={n_con:,})", color=COLOR_BASE)
b_es = ax.barh(y_pos + h_bar / 2, df_etica_comp["TPR_sin_ceros"] * 100, height=h_bar,
               label=f"Sin Ceros (N={n_sin:,})", color=COLOR_ACTIVO)

ax.set_yticks(y_pos)
ax.set_yticklabels(df_etica_comp["macro_genero"])
ax.set_xlabel("Tasa de Captura de Hits Reales — TPR (%)")
ax.set_title(
    f"TPR por Macro-Género (variación {min_delta:+.1f} a {max_delta:+.1f} pp; "
    f"menor cobertura en {min_gen}: {min_tpr:.1f}%)",
    pad=28
)
ax.set_xlim(0, 110)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2)

for bar, d_pp in zip(b_es, df_etica_comp["Delta_TPR_pp"]):
    w_val = bar.get_width()
    ax.annotate(f"{w_val:.1f}% ({d_pp:+.1f} pp)",
                (w_val + 1.0, bar.get_y() + bar.get_height() / 2),
                va="center", fontsize=8.3, fontweight="bold", color="#0F766E")

plt.tight_layout()
plt.savefig(OUT_IMAGES / "03_equidad_macro_genero_tpr.png")
plt.close()


# --- GRÁFICO 4: Sensibilidad de K-Prototypes según peso gamma ---
fig, ax1 = plt.subplots(figsize=(9.2, 4.8))
gammas = df_kproto["gamma"].astype(str)

l1 = ax1.plot(gammas, df_kproto["silueta_audio"], marker="o", linewidth=2.3,
              color=COLOR_SEC, label="Silueta Acústica (cohesión sonora)")
ax1.axhline(0, color=COLOR_REF, linestyle="--", linewidth=1)
ax1.set_xlabel("Parámetro γ en K-Prototypes (peso de variables categóricas)")
ax1.set_ylabel("Coeficiente de Silueta (Audio)", color=COLOR_SEC)
ax1.tick_params(axis="y", labelcolor=COLOR_SEC)
ax1.set_ylim(-0.055, 0.22)

for i, val in enumerate(df_kproto["silueta_audio"]):
    if val >= 0:
        ax1.annotate(f"{val:.3f}", (i, val + 0.011), ha="center", va="bottom",
                     fontsize=9, fontweight="bold", color=COLOR_SEC)
    else:
        ax1.annotate(f"{val:.3f}", (i, val - 0.011), ha="center", va="top",
                     fontsize=9, fontweight="bold", color=COLOR_SEC)

ax2 = ax1.twinx()
ax2.spines["top"].set_visible(False)
ax2.grid(False)
l2 = ax2.plot(gammas, df_kproto["ami_track_genre"], marker="s", linestyle="-.", linewidth=2,
              color=COLOR_ACTIVO, label="AMI con track_genre (alineación de género)")
ax2.set_ylabel("Adjusted Mutual Information (AMI)", color=COLOR_ACTIVO)
ax2.tick_params(axis="y", labelcolor=COLOR_ACTIVO)
ax2.set_ylim(0.05, 0.25)

lines = l1 + l2
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, frameon=False, loc="upper right")
ax1.set_title("Sensibilidad de K-Prototypes: aumentar γ degrada la cohesión acústica y el AMI (γ ≥ 4.5)")

plt.tight_layout()
plt.savefig(OUT_IMAGES / "04_sensibilidad_kprototypes_gamma.png")
plt.close()

print("Generación completada.")
print(f"Reportes: {OUT_RESULTS.resolve()}")
print(f"Gráficos: {OUT_IMAGES.resolve()}")