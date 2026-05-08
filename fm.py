"""
Group 12: Bull Call Spread & Bear Put Spread Strategies
Financial Derivatives Course Project

This script implements, prices (via Black-Scholes), and visualises
payoff/profit diagrams for the Bull Call Spread and Bear Put Spread.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import norm

# ---------------------------------------------------------------------------
# 1.  Black-Scholes Pricing
# ---------------------------------------------------------------------------

def black_scholes(S, K, T, r, sigma, option_type='call'):
    """
    Compute European option price using the Black-Scholes-Merton formula.

    Parameters
    ----------
    S : float  – Current underlying price
    K : float  – Strike price
    T : float  – Time to expiration (years)
    r : float  – Risk-free rate (annual, continuous compounding)
    sigma : float – Volatility of underlying (annual)
    option_type : str – 'call' or 'put'

    Returns
    -------
    float – Theoretical option price
    """
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == 'call':
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return price


# ---------------------------------------------------------------------------
# 2.  Strategy Parameters
# ---------------------------------------------------------------------------

S0    = 100.0   # Current stock price ($)
r     = 0.05    # Risk-free rate (5%)
sigma = 0.20    # Volatility (20%)
T     = 0.50    # Time to expiration (6 months)

# Bull Call Spread: buy call K1, sell call K2  (K1 < K2)
# Using 100/110 so the long leg (100) is closer to the forward price and has higher Vega
K1_bull = 100.0
K2_bull = 110.0

# Bear Put Spread: buy put K2, sell put K1  (K1 < K2)
# Using 90/100 so the long leg (100) is closer to the forward price and has higher Vega
K1_bear = 90.0
K2_bear = 100.0

# Price options via Black-Scholes
C1 = black_scholes(S0, K1_bull, T, r, sigma, 'call')   # Long call premium
C2 = black_scholes(S0, K2_bull, T, r, sigma, 'call')   # Short call premium

P2 = black_scholes(S0, K2_bear, T, r, sigma, 'put')    # Long put premium
P1 = black_scholes(S0, K1_bear, T, r, sigma, 'put')    # Short put premium

net_debit_bull = C1 - C2      # Net cost of bull call spread
net_debit_bear = P2 - P1      # Net cost of bear put spread

print("=" * 55)
print("  BLACK-SCHOLES OPTION PRICES")
print("=" * 55)
print(f"  S0={S0}, r={r}, sigma={sigma}, T={T} yr")
print("-" * 55)
print(f"  Bull Call Spread")
print(f"    Long  Call  K={K1_bull}: C1 = ${C1:.4f}")
print(f"    Short Call  K={K2_bull}: C2 = ${C2:.4f}")
print(f"    Net Debit           : ${net_debit_bull:.4f}")
print("-" * 55)
print(f"  Bear Put Spread")
print(f"    Long  Put   K={K2_bear}: P2 = ${P2:.4f}")
print(f"    Short Put   K={K1_bear}: P1 = ${P1:.4f}")
print(f"    Net Debit           : ${net_debit_bear:.4f}")
print("=" * 55)


# ---------------------------------------------------------------------------
# 3.  Payoff & Profit Functions at Expiration
# ---------------------------------------------------------------------------

ST = np.linspace(60, 140, 500)   # Range of terminal stock prices

# --- Bull Call Spread ---
payoff_long_call  = np.maximum(ST - K1_bull, 0)
payoff_short_call = -np.maximum(ST - K2_bull, 0)
payoff_bull = payoff_long_call + payoff_short_call
profit_bull = payoff_bull - net_debit_bull

max_profit_bull = K2_bull - K1_bull - net_debit_bull
max_loss_bull   = -net_debit_bull
breakeven_bull  = K1_bull + net_debit_bull

# --- Bear Put Spread ---
payoff_long_put  = np.maximum(K2_bear - ST, 0)
payoff_short_put = -np.maximum(K1_bear - ST, 0)
payoff_bear = payoff_long_put + payoff_short_put
profit_bear = payoff_bear - net_debit_bear

max_profit_bear = K2_bear - K1_bear - net_debit_bear
max_loss_bear   = -net_debit_bear
breakeven_bear  = K2_bear - net_debit_bear

print("\n  STRATEGY ANALYTICS")
print("=" * 55)
print(f"  Bull Call Spread")
print(f"    Max Profit  : ${max_profit_bull:.4f}")
print(f"    Max Loss    : ${max_loss_bull:.4f}")
print(f"    Breakeven   : ${breakeven_bull:.4f}")
print("-" * 55)
print(f"  Bear Put Spread")
print(f"    Max Profit  : ${max_profit_bear:.4f}")
print(f"    Max Loss    : ${max_loss_bear:.4f}")
print(f"    Breakeven   : ${breakeven_bear:.4f}")
print("=" * 55)


# ---------------------------------------------------------------------------
# 4.  Plotting
# ---------------------------------------------------------------------------

BULL_GREEN  = '#2ecc71'
BULL_RED    = '#e74c3c'
BEAR_BLUE   = '#3498db'
BEAR_ORANGE = '#e67e22'
GRAY        = '#7f8c8d'

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Bull Call Spread & Bear Put Spread — Payoff & Profit Diagrams',
             fontsize=14, fontweight='bold', y=1.01)

# ---- (a) Bull Call Spread ----
ax1 = axes[0]
ax1.axhline(0, color=GRAY, lw=0.8, ls='--')
ax1.fill_between(ST, profit_bull, 0,
                 where=(profit_bull >= 0), alpha=0.25, color=BULL_GREEN, label='_nolegend_')
ax1.fill_between(ST, profit_bull, 0,
                 where=(profit_bull < 0),  alpha=0.25, color=BULL_RED,   label='_nolegend_')
ax1.plot(ST, payoff_bull,  color=GRAY,       lw=1.6, ls='--', label='Payoff at expiration')
ax1.plot(ST, profit_bull,  color=BULL_GREEN, lw=2.4, label='Profit / Loss')
ax1.axvline(K1_bull, color='navy', lw=1, ls=':', alpha=0.7)
ax1.axvline(K2_bull, color='navy', lw=1, ls=':', alpha=0.7)
ax1.axvline(breakeven_bull, color='darkorange', lw=1.4, ls='-.', label=f'Breakeven (${breakeven_bull:.2f})')
ax1.axhline(max_profit_bull, color=BULL_GREEN, lw=1, ls=':', alpha=0.6)
ax1.axhline(max_loss_bull,   color=BULL_RED,   lw=1, ls=':', alpha=0.6)
ax1.text(K1_bull, ax1.get_ylim()[0] if ax1.get_ylim()[0] < -2 else -8,
         f'K₁={K1_bull}', ha='center', va='top', fontsize=9, color='navy')
ax1.text(K2_bull, ax1.get_ylim()[0] if ax1.get_ylim()[0] < -2 else -8,
         f'K₂={K2_bull}', ha='center', va='top', fontsize=9, color='navy')
ax1.annotate(f'Max Profit\n${max_profit_bull:.2f}',
             xy=(K2_bull + 5, max_profit_bull), fontsize=8.5, color=BULL_GREEN,
             va='center', bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=BULL_GREEN, alpha=0.7))
ax1.annotate(f'Max Loss\n${max_loss_bull:.2f}',
             xy=(K1_bull - 5, max_loss_bull), fontsize=8.5, color=BULL_RED,
             va='center', ha='right', bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=BULL_RED, alpha=0.7))
ax1.set_title('(a) Bull Call Spread', fontsize=12, fontweight='bold')
ax1.set_xlabel('Stock Price at Expiration ($)', fontsize=10)
ax1.set_ylabel('Profit / Loss ($)', fontsize=10)
ax1.legend(fontsize=9)
ax1.set_xlim(60, 140)
ax1.set_ylim(-12, 14)
ax1.grid(True, alpha=0.3)

# ---- (b) Bear Put Spread ----
ax2 = axes[1]
ax2.axhline(0, color=GRAY, lw=0.8, ls='--')
ax2.fill_between(ST, profit_bear, 0,
                 where=(profit_bear >= 0), alpha=0.25, color=BEAR_BLUE,   label='_nolegend_')
ax2.fill_between(ST, profit_bear, 0,
                 where=(profit_bear < 0),  alpha=0.25, color=BEAR_ORANGE, label='_nolegend_')
ax2.plot(ST, payoff_bear,  color=GRAY,      lw=1.6, ls='--', label='Payoff at expiration')
ax2.plot(ST, profit_bear,  color=BEAR_BLUE, lw=2.4, label='Profit / Loss')
ax2.axvline(K1_bear, color='navy', lw=1, ls=':', alpha=0.7)
ax2.axvline(K2_bear, color='navy', lw=1, ls=':', alpha=0.7)
ax2.axvline(breakeven_bear, color='darkorange', lw=1.4, ls='-.', label=f'Breakeven (${breakeven_bear:.2f})')
ax2.axhline(max_profit_bear, color=BEAR_BLUE,   lw=1, ls=':', alpha=0.6)
ax2.axhline(max_loss_bear,   color=BEAR_ORANGE, lw=1, ls=':', alpha=0.6)
ax2.text(K1_bear, -8, f'K₁={K1_bear}', ha='center', va='top', fontsize=9, color='navy')
ax2.text(K2_bear, -8, f'K₂={K2_bear}', ha='center', va='top', fontsize=9, color='navy')
ax2.annotate(f'Max Profit\n${max_profit_bear:.2f}',
             xy=(K1_bear - 5, max_profit_bear), fontsize=8.5, color=BEAR_BLUE,
             va='center', ha='right', bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=BEAR_BLUE, alpha=0.7))
ax2.annotate(f'Max Loss\n${max_loss_bear:.2f}',
             xy=(K2_bear + 5, max_loss_bear), fontsize=8.5, color=BEAR_ORANGE,
             va='center', bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=BEAR_ORANGE, alpha=0.7))
ax2.set_title('(b) Bear Put Spread', fontsize=12, fontweight='bold')
ax2.set_xlabel('Stock Price at Expiration ($)', fontsize=10)
ax2.set_ylabel('Profit / Loss ($)', fontsize=10)
ax2.legend(fontsize=9)
ax2.set_xlim(60, 140)
ax2.set_ylim(-12, 14)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig1_payoff_diagrams.pdf', dpi=300, bbox_inches='tight')
plt.savefig('fig1_payoff_diagrams.png', dpi=300, bbox_inches='tight')
print("\nFigure saved: fig1_payoff_diagrams.pdf / .png")


# ---------------------------------------------------------------------------
# 5.  Sensitivity: Profit vs. Volatility & Time
# ---------------------------------------------------------------------------

fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
fig2.suptitle('Sensitivity Analysis', fontsize=13, fontweight='bold', y=1.01)

sigmas = [0.10, 0.20, 0.30, 0.40]
colors_vol = ['#1abc9c', '#3498db', '#9b59b6', '#e74c3c']

# (c) Profit vs sigma — evaluated at a mid-point stock price for illustration
ST_mid = np.linspace(60, 140, 500)

ax3 = axes2[0]
for sig, col in zip(sigmas, colors_vol):
    c1 = black_scholes(S0, K1_bull, T, r, sig, 'call')
    c2 = black_scholes(S0, K2_bull, T, r, sig, 'call')
    nd = c1 - c2
    pay = np.maximum(ST_mid - K1_bull, 0) - np.maximum(ST_mid - K2_bull, 0)
    prf = pay - nd
    ax3.plot(ST_mid, prf, color=col, lw=1.8, label=f'σ={int(sig*100)}%')
ax3.axhline(0, color=GRAY, lw=0.8, ls='--')
ax3.set_title('(c) Bull Call Spread — Profit vs. Volatility', fontsize=11, fontweight='bold')
ax3.set_xlabel('Stock Price at Expiration ($)', fontsize=10)
ax3.set_ylabel('Profit / Loss ($)', fontsize=10)
ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3)
ax3.set_xlim(60, 140)

# (d) Profit vs time-to-expiry — Bear Put Spread
Ts = [0.25, 0.50, 0.75, 1.00]
colors_t = ['#f39c12', '#27ae60', '#2980b9', '#8e44ad']

ax4 = axes2[1]
for t_exp, col in zip(Ts, colors_t):
    p2 = black_scholes(S0, K2_bear, t_exp, r, sigma, 'put')
    p1 = black_scholes(S0, K1_bear, t_exp, r, sigma, 'put')
    nd = p2 - p1
    pay = np.maximum(K2_bear - ST_mid, 0) - np.maximum(K1_bear - ST_mid, 0)
    prf = pay - nd
    ax4.plot(ST_mid, prf, color=col, lw=1.8, label=f'T={t_exp} yr')
ax4.axhline(0, color=GRAY, lw=0.8, ls='--')
ax4.set_title('(d) Bear Put Spread — Profit vs. Time to Expiry', fontsize=11, fontweight='bold')
ax4.set_xlabel('Stock Price at Expiration ($)', fontsize=10)
ax4.set_ylabel('Profit / Loss ($)', fontsize=10)
ax4.legend(fontsize=9); ax4.grid(True, alpha=0.3)
ax4.set_xlim(60, 140)

plt.tight_layout()
plt.savefig('fig2_sensitivity.pdf', dpi=300, bbox_inches='tight')
plt.savefig('fig2_sensitivity.png', dpi=300, bbox_inches='tight')
print("Figure saved: fig2_sensitivity.pdf / .png")

plt.show()