#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 15 16:32:27 2026

@author: rotunno
"""

# %% Imports
import matplotlib.pyplot as plt

plt.ioff()

# %% Configuração de estilo

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.8,
})

# %% Dados

N = [2500, 5000, 7500, 9896]
f1_ce_strict = [74.14, 76.47, 77.40, 77.85]
f1_uce_strict = [75.26, 77.00, 77.97, 78.35]

f1_ce_relaxed = [88.31, 90.11, 90.89, 91.18]
f1_uce_relaxed = [89.45, 90.56, 91.35, 91.49]

# %% Figsize mais "achatado" para economizar altura na coluna

fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.8), sharex=True)

# --- Subplot 1: F1-Score Estrito ---
axes[0].plot(N, f1_ce_strict, marker='s', color='#1f77b4', linewidth=1.5, markersize=4, label='CE Tradicional')
axes[0].plot(N, f1_uce_strict, marker='o', color='#d62728', linewidth=1.5, markersize=4, label='U-CE')
axes[0].set_title("(a) F1-Score Estrito (0 pixels)", fontweight='bold')
axes[0].set_ylabel("F1-Score (%)")
axes[0].set_ylim(73.5, 79.5) # Leve ajuste para margem
axes[0].legend(loc="lower right", frameon=True, edgecolor='#cccccc')

# --- Subplot 2: F1-Score Relaxado ---
axes[1].plot(N, f1_ce_relaxed, marker='s', color='#1f77b4', linewidth=1.5, markersize=4, linestyle='--')
axes[1].plot(N, f1_uce_relaxed, marker='o', color='#d62728', linewidth=1.5, markersize=4, linestyle='--')
axes[1].set_title("(b) F1-Score Relaxado (3 pixels)", fontweight='bold')
axes[1].set_ylabel("F1-Score (%)")
axes[1].set_xlabel("Tamanho do Treino (N)")
axes[1].set_xticks(N)
axes[1].set_ylim(87.5, 92.5) # Leve ajuste para margem

# Estilização compartilhada
for ax in axes:
    ax.grid(True, linestyle=':', alpha=0.6, color='#aaaaaa')

# tight_layout com pad reduzido elimina margens brancas extras
plt.tight_layout(pad=0.4)
    
# Salvar a imagem
plt.savefig("evolucao_f1_ce_uce.pdf", dpi=300, bbox_inches='tight')
plt.show()