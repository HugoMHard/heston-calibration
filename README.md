# Calibration de Heston sur options SPY

Black-Scholes suppose une volatilité constante ; le marché la contredit (le « smile »). Ce projet calibre le modèle de **Heston** (volatilité stochastique) sur les options SPY, puis montre que ça change le prix d'un produit à barrière.

| Résultat | Valeur |
| --- | --- |
| Options utilisées | 1 954, 17 échéances (snapshot du 9 déc. 2026) |
| Erreur de calibration | **0,84 point de volatilité** (RMSE) |
| Corrélation prix-volatilité ρ | **−0,74** |
| Call à barrière 90 %, Heston vs Black-Scholes | **−4,9 %** |

Le détail pas à pas, avec les choix faits et les graphiques, est dans [notebooks/results.ipynb](notebooks/results.ipynb).

## Données

- Source : chaînes d'options SPY via `yfinance`, figées en parquet dans `data/` (un fichier par jour : Yahoo ne donne que l'état du jour).
- Prix de l'option = **mid** `(bid + ask) / 2`.
- Filtres (hypothèses de départ) : bid > 0, spread bid-ask ≤ 20 % du mid, strike entre 80 % et 120 % du cours, maturité entre 2 semaines et 1 an, options **hors de la monnaie** uniquement.

| Étape | Lignes restantes |
| --- | --- |
| Brut | 9 757 |
| bid > 0 | 9 033 |
| spread ≤ 20 % | 8 256 |
| strike 80–120 % | 5 621 |
| OTM, 14 à 365 jours, vol implicite calculable | 1 954 |

## Méthode

1. **Volatilité implicite** : le σ qui, dans Black-Scholes, redonne le prix observé (`brentq`, σ entre 1 % et 300 %).
2. **Forward F** par échéance, par la parité call-put `F = K + e^(rT)(C − P)`, estimé sur les strikes à ±5 % du cours. Le taux r est le T-bill américain 13 semaines (`^IRX`). Estimer aussi r avec la pente de C − P donnait des taux absurdes (−4 % à −20 %) : la pente est mal déterminée et faussée par les options loin de la monnaie.
3. **Heston** :
   `dS = rS dt + √v S dW¹`, `dv = κ(θ − v) dt + ξ√v dW²`, `corr(dW¹, dW²) = ρ`.
   Prix semi-fermé `C = e^(−rT)(F·P₁ − K·P₂)`, avec `P_j = ½ + (1/π)∫ Re[e^(−iu ln(K/F)) φ_j(u)/(iu)] du` et la fonction caractéristique sous la forme d'Albrecher et al. (pas de saut du logarithme complexe).
4. **Calibration** : `least_squares` avec bornes, plusieurs départs aléatoires, sur toutes les maturités ensemble. Les écarts de prix sont divisés par le vega (≈ écarts en volatilité implicite) ; le RMSE final est mesuré en volatilité.
5. **Monte Carlo** : schéma d'Euler *full truncation*, tirages antithétiques, 1 000 pas par an ; Black-Scholes = le même moteur avec ξ = 0 et les mêmes nombres aléatoires.

## Résultats

**Le smile de SPY** : la volatilité implicite est bien plus haute pour les strikes bas, et la pente s'aplatit avec la maturité.

![smile](figures/smile.png)

**Heston calibré contre le marché**, pour quatre maturités :

![ajustement](figures/heston_fit.png)

| v₀ | κ | θ | ξ | ρ | RMSE (pts de vol) |
| --- | --- | --- | --- | --- | --- |
| 0,042 | 11,6 | 0,046 | 2,21 | −0,74 | 0,84 |

**Stabilité.** Trois calibrations avec des graines différentes donnent le même jeu de paramètres. Sur un autre jour (7 déc.), on trouve ρ = −0,76, θ = 0,048, ξ = 2,09, κ = 10,3 et un RMSE de 0,79 : seul v₀ bouge (0,051 contre 0,042), ce qui est normal car il suit le niveau de volatilité du moment.

**Call down-and-out** (strike = forward, maturité 295 jours, 200 000 trajectoires) :

| Produit | Black-Scholes | Heston | Écart |
| --- | --- | --- | --- |
| Call vanille | 48,55 ± 0,14 | 48,02 ± 0,12 | −1,1 % |
| Barrière 90 % | 43,98 ± 0,14 | 41,81 ± 0,12 | **−4,9 %** |
| Barrière 80 % | 48,47 ± 0,14 | 47,34 ± 0,12 | −2,3 % |
| Barrière 70 % | 48,55 ± 0,14 | 47,96 ± 0,12 | −1,2 % |

Avec ρ < 0, les fortes baisses sont plus probables sous Heston : le call est plus souvent supprimé, donc moins cher. Black-Scholes sous-estime ce risque, surtout quand la barrière est proche. L'écart de −1,1 % sur le call vanille vient de la calibration (Heston reproduit la vol à la monnaie à moins d'un point près) : c'est la base à retrancher pour isoler l'effet de la barrière.

## Limites

- **Un seul jour de marché** pour la calibration ; la stabilité n'est vérifiée que sur deux jours.
- **Paramètres extrêmes** : κ ≈ 11,6 et ξ ≈ 2,2 sont hors des valeurs usuelles sur actions (κ de 0,5 à 5, ξ de 0,2 à 1,5), et la condition de Feller (2κθ > ξ²) est fortement violée (1,07 contre 4,87). Ils servent à reproduire la pente très raide des échéances courtes avec un seul jeu de paramètres. Le Monte Carlo en tient compte : à 252 pas/an, le prix du call était trop haut de 3 à 5 erreurs-types, à 1 000 pas/an l'écart passe sous 1,5.
- **Options américaines** traitées comme européennes (on garde les OTM pour limiter le biais).
- **Un seul taux** (13 semaines) pour toutes les maturités.
- **Barrière** surveillée à chaque pas de simulation (≈ 4 fois par jour), plus souvent qu'à la clôture quotidienne d'un vrai contrat : probabilité de sortie un peu surestimée.
- Validation Monte Carlo faite sur le call européen uniquement.

## Pistes d'amélioration

Volatilité locale-stochastique (Dupire + facteur de levier, sur une surface SVI sans arbitrage) ; schéma QE d'Andersen pour la variance ; autocall ; calibration d'une courbe de taux.

## Reproduire

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/data.py      # télécharge le snapshot du jour dans data/ (marché ouvert de préférence)
pytest                  # tests de Heston et du Monte Carlo
```

`data/` n'est pas versionné. Le notebook lit le snapshot `2026-12-09` (variable `DAY`) : pour le relancer, télécharger un snapshot avec `src/data.py` pendant les heures de marché et adapter `DAY`.

## Structure

```text
src/
  data.py        téléchargement, nettoyage, forward, volatilité implicite du marché
  bs.py          Black-Scholes et volatilité implicite
  heston.py      fonction caractéristique et prix semi-fermé
  calibrate.py   calibration
  mc.py          Monte Carlo, call à barrière
tests/           Heston (limite Black-Scholes, bornes, pente) et Monte Carlo
notebooks/       results.ipynb : le raisonnement pas à pas
figures/         graphiques utilisés dans ce README
```
