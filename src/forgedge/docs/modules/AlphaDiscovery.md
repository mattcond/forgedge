# FORGE — Alpha Discovery Pipeline
> Secondo modulo della pipeline di ricerca quantitativa FORGE.
> Riceve gli **Event Candidate** da Event Discovery, **deriva dai dati** il
> target economico di ciascun evento (orizzonte, sell_pct, direzione), lo
> conferma out-of-sample e ne misura il potere predittivo. Seleziona i
> candidati con evidenza statistica sufficiente e li formalizza in un
> **Alpha Contract** — l'artefatto che Rule Discovery consuma per rispondere
> "Edge / Non-Edge".

---

## Indice

1. [Posizionamento nella Pipeline](#1-posizionamento-nella-pipeline)
2. [Il Contratto Alpha — Formato e Semantica](#2-il-contratto-alpha--formato-e-semantica)
3. [Step 1 — Derivare il Target di Valutazione](#3-step-1--derivare-il-target-di-valutazione)
4. [Step 2 — Analisi della Struttura di Mercato](#4-step-2--analisi-della-struttura-di-mercato)
5. [Step 3 — IC Measurement: Misurare il Potere Predittivo](#5-step-3--ic-measurement-misurare-il-potere-predittivo)
6. [Step 4 — Win Rate Analysis: Quantificare l'Edge](#6-step-4--win-rate-analysis-quantificare-ledge)
7. [Step 5 — Regime Sensitivity Analysis](#7-step-5--regime-sensitivity-analysis)
8. [Step 6 — Alpha Scoring e Ranking](#8-step-6--alpha-scoring-e-ranking)
9. [Step 7 — Compilare l'Alpha Contract](#9-step-7--compilare-lalpha-contract)
10. [Step 8 — Handoff e Risposta di Rule Discovery](#10-step-8--handoff-e-risposta-di-rule-discovery)
11. [Esempio Concreto: Valutazione di proto-RI_01](#11-esempio-concreto-valutazione-di-proto-ri_01)
12. [Step 9 — Composizione guidata dal grado (two-pass, issue #254 Fase 8)](#12-step-9--composizione-guidata-dal-grado-two-pass-issue-254-fase-8)
13. [Step 10 — Etichettatura di allineamento al mercato e via di promozione AUC (idea B/C)](#13-step-10--etichettatura-di-allineamento-al-mercato-e-via-di-promozione-auc-idea-bc)
14. [Generalizzazione ad Altri Ticker](#14-generalizzazione-ad-altri-ticker)
15. [Anti-pattern e Falsi Alpha](#15-anti-pattern-e-falsi-alpha)
    - [Multiple Testing e False Discovery Rate](#-overfitting-per-multiple-testing)

---

## 1. Posizionamento nella Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                        PIPELINE FORGE                                │
│                                                                     │
│  ┌─────────────────────┐                                            │
│  │  EVENT DISCOVERY    │  Costruisce e filtra eventi booleani       │
│  │  Input:  Variable   │  senza guardare il forward return          │
│  │          Catalog    │                                            │
│  │  Output: Event      │                                            │
│  │          Candidates │                                            │
│  └──────────┬──────────┘                                            │
│             │ Event Candidates                                      │
│             ▼                                                       │
│  ┌─────────────────────┐                                            │
│  │  ALPHA DISCOVERY    │  ← questo modulo                          │
│  │  Input:  Event      │  Misura il potere predittivo               │
│  │          Candidates │  Seleziona i candidati validi              │
│  │  Output: Alpha      │  Formalizza l'Alpha Contract               │
│  │          Contract   │                                            │
│  └──────────┬──────────┘                                            │
│             │ Alpha Contract                                        │
│             ▼                                                       │
│  ┌─────────────────────┐                                            │
│  │  RULE DISCOVERY     │  Traduce in regola operativa               │
│  │  Input:  Alpha      │  Verifica eseguibilità (fee, fill rate,    │
│  │          Contract   │  PF, WR)                                   │
│  │  Output: Edge /     │                                            │
│  │          Non-Edge   │                                            │
│  └──────────┬──────────┘                                            │
│             │ Regola validata + parametri                           │
│             ▼                                                       │
│  ┌─────────────────────┐                                            │
│  │  RULE REGISTRY      │  Deduplica e gestisce il portfolio         │
│  └──────────┬──────────┘                                            │
│             │                                                       │
│             ▼                                                       │
│  ┌─────────────────────┐                                            │
│  │  STRATEGIST (QHF)   │  Deploy in produzione                     │
│  └─────────────────────┘                                            │
└─────────────────────────────────────────────────────────────────────┘
```

### Responsabilità di ciascun modulo

| Modulo | Responsabilità | Input | Output |
|---|---|---|---|
| **Event Discovery** | Generare tutti gli eventi booleani possibili dal catalogo e filtrare per struttura temporale | Variable Catalog | Event Candidates |
| **Alpha Discovery** | Misurare il potere predittivo degli Event Candidate rispetto al target economico | Event Candidates | Alpha Contract |
| **Rule Discovery** | Tradurre l'alpha in regola operativa e validarne l'eseguibilità | Alpha Contract | Edge/NonEdge + parametri |
| **Rule Registry** | Deduplicare, testare cross-ticker, esportare il portfolio di regole | Regole validate | Tabella piatta + report HTML |

### Principio di separazione

**Event Discovery** risponde alla domanda: _"questo evento ha struttura temporale stabile e non banale?"_
**Alpha Discovery** risponde alla domanda: _"questo evento predice il target economico con significatività statistica?"_
**Rule Discovery** risponde alla domanda: _"questo pattern è operazionalmente sfruttabile al netto di fee, fill e rischio?"_
**Rule Registry** risponde alla domanda: _"questa regola è distinta dalle esistenti e si generalizza su altri ticker?"_

Ogni modulo opera su un dominio distinto. Alpha Discovery **non genera nuovi eventi, non modifica soglie, non combina feature**. Riceve Event Candidate da Event Discovery e li misura rispetto al forward return.

---

## 2. Il Contratto Alpha — Formato e Semantica

L'Alpha Contract è l'artefatto di output: un documento strutturato che rappresenta
l'**interfaccia formale** tra Alpha Discovery e Rule Discovery.
Contiene esclusivamente l'Event Candidate selezionato e le sue misure statistiche
rispetto al target — nessun parametro operativo, nessuna soglia ottimizzata.

### Formato del contratto

```yaml
# ─────────────────────────────────────────────────────────────────────
# ALPHA CONTRACT
# ─────────────────────────────────────────────────────────────────────

alpha_id:          "ALPHA-ADAUSDC-1H-250101-003"
version:           "1.0"
discovery_date:    "2026-05-23"
status:            "HYPOTHESIS"   # HYPOTHESIS | VALIDATED | REJECTED | PARTIAL

# ── SCOPE ────────────────────────────────────────────────────────────
asset:             "ADAUSDC"
exchange:          "binance_spot"
timeframe:         "1H"
direction:         "long"

# ── ORIGINE ──────────────────────────────────────────────────────────
event_candidate_id: "EVT-close_rsi_25-ID×PR-P105-W096-P010"
event_expression:   "close_rsi_25 < 30.5 AND pr_close_rsi_25_96 < 0.10"

# ── TARGET DERIVATO ──────────────────────────────────────────────────
# Alpha Discovery non riceve parametri economici: il target è derivato
# in-sample per ciascun evento e replicato out-of-sample (vedi Step 1).
derived_target:
  holding_period_h: 3          # h* = argmax|z_h| (excess standardizzato, null a rotazione)
  sell_pct:         0.0420     # quantile MFE (mfe_quantile) a h*, barre attive IS
  direction:        "long"     # segno dell'excess log-return Δ_h*
  mean_advantage:   +0.0050    # Δ_h* firmato (excess log-return, convenzione long)
  base_rate:        0.235      # win rate senza filtro a (h*, sell_pct*)
  advantage_by_h:   {1: 0.0041, 3: 0.0050, 6: 0.0033, 12: 0.0011, 24: 0.0002}  # Δ_h
  t_stat_by_h:      {1: 2.1,    3: 2.6,    6: 1.7,    12: 0.6,    24: 0.1}      # z_h (rotazione)
  score_by_h:       {1: 2.1,    3: 2.6,    6: 1.7,    12: 0.6,    24: 0.1}      # |z_h|
  p_value_by_h:     {1: 0.041,  3: 0.022,  6: 0.094,  12: 0.51,   24: 0.93}    # rotazione
  h_sig:            [1, 3]      # orizzonti che superano Benjamini-Hochberg (diagnostica)
  statistically_weak: false    # h* ∈ h_sig → evidenza non marginale

# ── REPLAY OUT-OF-SAMPLE DEL TARGET DERIVATO ─────────────────────────
oos_validation:
  n_bars:          2690        # coda temporale mai usata nella derivazione
  n_activations:   97
  mean_advantage:  +0.0184     # orientato: positivo = favorevole al trade
  t_stat:          3.12
  p_value:         0.0011      # one-sided, attivi vs inattivi
  win_rate:        0.392
  base_rate:       0.241
  lift:            +0.151
  passed:          true        # diagnostica non bloccante — pesa sul voto A–D

# ── DESCRIZIONE ──────────────────────────────────────────────────────
pattern_family:    "mean_reversion_oversold"
description: >
  Quando il RSI a 25 periodi tocca un nuovo minimo relativo delle ultime
  96h (percentile rank < 10%) e il valore assoluto scende sotto 30.5
  (p10 storico), il prezzo tende a recuperare nelle successive 24h con
  win rate significativamente superiore al base rate.

economic_rationale: >
  Il RSI25 in oversold su 4 giorni indica esaurimento del momentum
  ribassista su scala swing. I venditori a breve termine sono esauriti,
  il book si svuota di sell orders e il rimbalzo avviene per ripristino
  della liquidità. La controparte è il retail panic seller che scarica
  ai minimi tecnici.

# ── EVIDENZA STATISTICA ──────────────────────────────────────────────
statistical_evidence:
  dataset_period:   "2025-01-01 to 2026-01-01"
  n_observations:   8964

  # IC della feature continua sottostante vs forward return
  underlying_feature:
    name:       "close_rsi_25"
    ic:         -0.0316
    p_value:    0.0029
    ic_rolling_stable: true   # IC non cambia segno nel tempo

  # Misure sull'Event Candidate binario
  event_stats:
    n_activations:  329
    win_rate:       0.415
    lift_vs_base:   +0.180
    fwd_return_mean: +0.0218
    cohens_d:       0.394
    t_stat:         5.34
    p_value:        0.000004

# ── REGIME SENSITIVITY ───────────────────────────────────────────────
regime_analysis:
  Q1_2025:
    regime:   "bear_correction"
    ic:       -0.0788
    p_value:  0.0003
    wr_cond:  0.535
    strength: "strong"

  Q2_2025:
    regime:   "mixed_volatile"
    ic:       -0.0456
    p_value:  0.0330
    wr_cond:  0.412
    strength: "moderate"

  Q3_2025:
    regime:   "uptrend"
    ic:       -0.0270
    p_value:  0.2049        # NON significativo
    wr_cond:  0.125
    strength: "negligible"

  Q4_2025:
    regime:   "bear_correction"
    ic:       -0.0772
    p_value:  0.0003
    wr_cond:  0.371
    strength: "strong"

regime_dependency:
  type:            "conditional"   # agnostic | conditional | specific
  active_regimes:  ["bear_correction", "mixed_volatile"]
  weak_regimes:    ["uptrend_continuous"]
  zero_months:     0

# ── HINTS PER RULE DISCOVERY ─────────────────────────────────────────
rule_discovery_hints:
  entry_mode:         "limit"
  buy_drop_pct_range: [0.006, 0.015]
  sell_pct_range:     [0.030, 0.050]
  target_h_range:     [12, 48]
  min_pf_target:      2.0
  min_wr_target:      0.70
  exclusion_conditions:
    - "Regime uptrend continuo (EMA9/25 > 1.01 su 1D)"
    - "Volume < 0.3× SMA25 (mercato illiquido)"

# ── ALPHA QUALITY SCORE ──────────────────────────────────────────────
alpha_score:
  ic_magnitude:    0.032
  lift:            0.180
  cohens_d:        0.394
  regime_breadth:  0.75
  composite_score: 0.68
  grade:           "B"          # A ≥ 0.75 | B ≥ 0.50 | C ≥ 0.25 | D < 0.25

# ── HANDOFF ──────────────────────────────────────────────────────────
handoff_status:            "PENDING_RULE_DISCOVERY"
rule_discovery_response:   null
```

### Campi obbligatori vs opzionali

| Campo | Obbligatorio | Note |
|---|---|---|
| `event_candidate_id`, `event_expression` | ✅ | Tracciabilità verso Event Discovery |
| `derived_target` (holding_period, sell_pct, direction, base_rate) | ✅ | Target derivato dai dati — baseline per Rule Discovery |
| `oos_validation` | ✅ | Conferma out-of-sample del target derivato |
| `description`, `economic_rationale` | ✅ | Leggibilità e falsifiability |
| `event_stats` (WR, lift, p-value) | ✅ | Evidenza statistica minima |
| `regime_analysis` | ✅ | Critico per capire quando l'alpha funziona |
| `rule_discovery_hints` | ✅ | Guida il modulo successivo |
| `underlying_feature.ic` | ⚠️ | Raccomandato — misura la forza del segnale continuo |
| `cohens_d` | ⚠️ | Raccomandato — effect size indipendente dalla scala |
| `alpha_score` | ⚠️ | Utile per priorizzare tra più candidati |

---

## 3. Step 1 — Derivare il Target di Valutazione

Alpha Discovery **non riceve parametri economici in input**: orizzonte,
sell_pct e direzione sono derivati dai dati, per ciascun Event Candidate.
Imporre un target a priori (es. "+4% in 24 barre") significherebbe misurare
ogni evento contro un'ipotesi arbitraria; derivarlo significa chiedere ai
dati *quando* e *quanto* l'evento sposta i rendimenti — e poi verificare
out-of-sample che la risposta non sia un artefatto della ricerca.

### 1.1 Split temporale IS/OOS

La tabella, ordinata cronologicamente, è divisa in due finestre
(`train_ratio`, default 0.7):

```
IN-SAMPLE  (primi 70%):  derivazione del target + tutte le misure (Step 1–6)
OUT-OF-SAMPLE (ultimi 30%): mai toccato dalla derivazione — replay del
                            target derivato (diagnostica per il voto A–D)
```

### 1.2 Derivazione per evento — excess log-return

La direzione **non è nella regola**: è nell'*excess return* rispetto al
contesto. Il forward return dopo un evento è `drift dell'asset` +
`reazione specifica del segnale`; su un asset in forte trend il drift domina e
un criterio sul rendimento condizionato assoluto (`|mean|/√h`) seleziona sempre
gli orizzonti lunghi, dove il segno è positivo per puro drift — derivando una
direzione spuria (entrambi gli eventi `long` anche quando uno è textbook short).
Per separare l'edge dal drift si lavora sull'**excess log-return**.

Per ogni Event Candidate, su una griglia di orizzonti candidati
(`horizon_grid`, `AlphaConfig.horizon_grid` di default `UNSET` e
session-resolved per classe di timeframe dal resolver di sessione —
`(1,2,4,8,12,24)` su 1H/4H, `(1,2,3,5,7,10)` su 1D e oltre, `(1,2,5,10,20,50)`
sotto l'ora; in standalone, senza sessione, `AlphaConfig.resolved()` ricade
su `(1,2,4,8,12,24)`):

```python
# Forward return in LOG space: r_h(t) = log(close[t+h] / close[t])
for h in horizon_grid:
    μ_base[h] = r_h.mean()                  # incondizionato, su TUTTE le barre valide
    μ_cond[h] = r_h[attive].mean()          # condizionato, sulle barre dell'evento
    Δ[h]      = μ_cond[h] - μ_base[h]        # EXCESS log-return (il drift si cancella)

    σ_null[h] = std( Δ[h] sotto rotazione circolare della maschera evento )
    z[h]      = Δ[h] / σ_null[h]            # excess standardizzato, robusto all'autocorr.

h_star         = argmax_h |z[h]|   (ristretto a h_sig se non vuoto)
direction      = "long" if Δ[h_star] > 0 else "short"
mean_advantage = Δ[h_star]

# sell_pct: quantile della Maximum Favorable Excursion a h* (barre attive IS)
sell_pct = max(quantile(MFE[attive], mfe_quantile), mfe_floor)
```

- **Log e non winsorizing.** I forward return crypto hanno outlier estremi
  (single bar fino a +70× → skew elevato). Il winsorizing distorce la baseline
  in modo asimmetrico e produce direzioni sbagliate; il log comprime gli outlier
  (`log(71) ≈ 4.26`) senza tagliarli, rivelando il segnale reale.
- **`h*`** massimizza `|z_h|`, l'excess standardizzato da un **null a rotazione
  circolare**. Una t-statistic naïve `Δ_h/(σ_cond/√n)` tratta le finestre forward
  *sovrapposte* come indipendenti: il denominatore si restringe con l'orizzonte,
  perciò per un evento **clusterizzato** (attivazioni a raffica — il caso comune)
  `|T_h|` si gonfia sugli orizzonti lunghi e `h*` si incolla al bordo lungo della
  griglia anche **senza edge reale**. Standardizzando con un null che riusa la
  *stessa* maschera evento ruotata contro i rendimenti, la scala è ricavata
  dall'autocorrelazione dei dati e quel bias sparisce.
- **`direction`** è il segno dell'excess `Δ_h*`, **mai imposto a priori**: la
  stessa regola (`RSI>80`) dà *short* in un bull run e *long* in un mercato
  flat, perché si legge solo l'eccesso sul drift prevalente.
- **`sell_pct`** è il quantile (`mfe_quantile`, default 0.5 = mediana, con
  floor `mfe_floor`, default 0.5%) della **Maximum Favorable Excursion** a h*
  sulle barre attive IS: la migliore escursione *raggiungibile* dal trade, non
  il rendimento medio a scadenza. Candidato take-profit che Rule Discovery
  raffina con la meccanica reale degli ordini.

#### Significatività e gate di direzione

Ogni **rotazione circolare** della maschera evento è un campione sotto l'ipotesi
nulla "il timing dell'evento è scorrelato dai rendimenti": preserva esattamente
il *clustering* delle attivazioni (e quindi la sovrapposizione delle finestre
forward) ma le scolla dai rendimenti. Da tutte le rotazioni si leggono `σ_null,h`
(per `z_h`) e la p-value a due code `p_h = (1 + #{|Δ^rot| ≥ |Δ_h|}) / (1 + #shift)`.
**Benjamini-Hochberg** (`fdr_q`) sui k orizzonti produce `h_sig`; se `h*` non è in
`h_sig` il target è marcato `statistically_weak`.

La **selezione di `h*`** resta sempre `argmax|z_h|` su tutta la griglia, ma la
**direzione è gated** (`require_significant_direction`, default `True`): quando
**nessun** orizzonte supera BH (`h_sig` vuoto, `statistically_weak=True`),
l'excess non è distinguibile dal null a *nessun* orizzonte, quindi `argmax|z_h|`
assegnerebbe una direzione a testa-o-croce — tipicamente il long del bordo lungo
guidato dal drift. In quel caso `direction = "undetermined"` → contratto REJECTED.

> **Esempio (DOGEUSDC 1H).** `RSI>80` ha profilo `z` che cambia segno (corto
> short, lungo long per drift), nessun orizzonte BH-significativo (`h_sig=()`):
> con il gate → `undetermined`. `RSI<20` ha `h_sig=(1,3)`, `h*=1` → `long`.

`direction` è quindi `undetermined` quando: nessun orizzonte produce un `Δ`
finito; **oppure** `|z_h*| < min_direction_t` (floor, default 0.5); **oppure**
(con `require_significant_direction`) il target è `statistically_weak`. Le altre
misure (`lift`, `cohens_d`, IC, OOS) restano diagnostiche non bloccanti che
pesano sul voto A–D. Per il comportamento legacy non-bloccante sulla direzione,
impostare `require_significant_direction=False`.

> Nota implementativa: tutte le `n−1` rotazioni sono valutate in un colpo via
> cross-correlazione circolare (FFT) — test **esatto**, deterministico, costo
> `O(n log n · k)`, nessun Monte Carlo né seed. Risolve il limite del bootstrap
> uniforme (che, ignorando l'autocorrelazione, su eventi clusterizzati senza edge
> reale produceva ~80% di falsi significativi incollati a h=48; con la rotazione
> scendono a ~5–25%).

Il profilo completo (`advantage_by_h` = Δ_h, `t_stat_by_h` = z_h,
`score_by_h` = |z_h|, `p_value_by_h`, `h_sig`, `statistically_weak`) viene
scritto nel contratto per trasparenza.

#### Modalità fixed-target (TargetOptimizer)

Quando l'utente ha già scelto il target — workflow **TargetOptimizer** — la
derivazione è ridondante e sovrascriverebbe l'intento. Impostando
`AlphaConfig.fixed_target = TargetConfig(horizon, min_return, side)`, lo Step 1
**salta la derivazione**: `holding_period_h`, `sell_pct` e `direction` vengono
dal `TargetConfig` (l'orizzonte è aggiunto alla grid dei forward return se
assente), `mean_advantage` è `NaN`. Tutto il resto (IC, win rate, lift,
Cohen's d, regime, OOS, FDR, scoring) gira invariato sul target fissato, quindi
il contratto è strutturalmente identico a uno standard. Poiché la `direction` è
sempre data dall'utente, nessun candidato finisce `undetermined`.

Con `fixed_target_diagnostic=True` (default) la derivazione viene comunque
eseguita in **read-only** per popolare i profili per-orizzonte e i campi di
convergenza `data_derived_horizon_h` / `data_derived_sell_pct`: quando
`data_derived_horizon_h ≈ horizon` e `data_derived_sell_pct ≈ min_return`, i
dati confermano in modo indipendente la scelta dell'utente. `statistically_weak`
riflette se l'orizzonte *dell'utente* supera Benjamini-Hochberg.

### 1.3 Target binario e base rate al target derivato

```python
# Estremo favorevole nelle successive h* barre (max per long, min per short)
fwd_ext = close.rolling(H_STAR).max().shift(-H_STAR)        # long
target  = (fwd_ext / close - 1 >= SELL_PCT).astype(float)

# Base rate: win rate senza alcun filtro a (h*, sell_pct*) — benchmark
base_rate = target[:split].mean()      # calcolato solo in-sample
```

> **Il base rate è il benchmark fondamentale.** Un Event Candidate con WR = 40%
> ha un lift di +16.5pp se il base rate è 23.5%, ma è inutile se il base rate
> è 38%. Poiché il target è per-evento, anche il base rate è per-evento.
> Tutti gli step successivi misurano la distanza dal base rate,
> non il WR assoluto.

#### Modalità del target binario — `target_mode` (`"abs"` | `"proj"`)

Il target ABS (`fwd_max/close − 1 ≥ sell_pct`) ha un difetto su asset in trend:
un evento che si attiva spesso durante un bull trend raccoglie il **premio del
trend**, non un edge predittivo genuino — il lift IS è gonfiato e crolla in OOS
(regime diverso). `target_mode="proj"` (default) misura il rendimento in
**eccesso sul trend locale** con la formula **PROJ_LOG**:

```python
w        = round(trend_sma_mult * H_STAR)   # finestra SMA in barre (default 2*H)
sma      = close.rolling(w).mean()
sma_prev = sma.shift(H_STAR)
log_excess = log(fwd_max / close) - log(sma / sma_prev)   # prezzo vs trend
target     = (log_excess >= log(1 + SELL_PCT)).astype(float)   # solo long
```

È il log-ratio della performance del prezzo rispetto a quella del trend sullo
stesso span (shift del lookback = `H_STAR`). La forma logaritmica è simmetrica,
time-additive e comprime i bar estremi IS che gonfiano il lift senza
generalizzare. Evidenza su ADA 1D (H=10, R=10%): il rapporto lift OOS/IS passa da
~0.54 (ABS) a ~1.0 (PROJ), e la quota di eventi con lift OOS > IS da 34% a 51%.

**Tutto in barre, nessun vincolo di timeframe.** `H_STAR` è in barre e la
finestra del trend è `round(trend_sma_mult · H_STAR)` barre — `trend_sma_mult`
(default `2.0`, configurabile su `AlphaConfig`/`TargetConfig`) scala il
livellamento del trend rispetto all'orizzonte, quindi la formula si auto-adatta a
qualsiasi timeframe (1m, 1H, 1D…) senza parametri temporali hardcoded. Su
timeframe molto rumorosi alza `trend_sma_mult` per un trend più liscio; abbassalo
per seguire l'orizzonte più da vicino.

**Asimmetria long/short.** PROJ vale **solo per long**. Per short il trend
ribassista **è** l'alpha da catturare, non rumore da sottrarre: applicare PROJ
richiederebbe un crollo estremo (trend + sell_pct sommati) e fa collassare il
base rate OOS. Quindi `direction="short"` reverte silenziosamente ad ABS
(`logger.debug`). PROJ richiede `(trend_sma_mult+1)·H` barre di warmup (finestra
SMA + shift H; `3·H` col default): se la
storia è insufficiente, reverte ad ABS con `logger.warning`.

`sell_pct*` resta in **unità semplici assolute** anche in PROJ (RuleDiscovery
invariato): è il percentile dell'MFE semplice condizionato ai bar con eccesso
genuino (log-excess ≥ 0). *Limitazione residua:* `sell_pct*` è stabile nella
misura in cui il trend futuro assomiglia a quello IS.

> **Nota su `_derive_target`.** La derivazione di direzione/orizzonte resta
> invariata: usa già `delta = mu_cond − mu_base` (sottrae il drift globale, non
> il trend locale bar-per-bar). Applicare il trend locale alla derivazione
> cambierebbe `h*` nel 65% dei casi e invertirebbe la direzione nel 13% — fuori
> scope per questa release. PROJ tocca solo il *target binario* (Step 1.3).

`target_mode="abs"` ripristina il comportamento legacy. Il default di
`binary_target()` (caller diretti) resta `"abs"` per retrocompatibilità; il
default di `AlphaConfig`/`TargetConfig` è `"proj"`.

### 1.4 Conferma out-of-sample del target derivato

Selezionare `h*` ottimizzando sulla griglia è comunque un'ottimizzazione
in-sample (horizon snooping): senza contromisure il vantaggio misurato è
sistematicamente sovrastimato. La contromisura è strutturale: il target
derivato viene replicato sulla coda OOS, che non ha avuto alcun ruolo nella
derivazione:

```
mean_advantage_oos  orientato (positivo = favorevole alla direzione derivata)
t-test one-sided    attivi vs inattivi sulla coda OOS
win_rate / base_rate / lift   a (h*, sell_pct*, direction*) su OOS
```

`passed = true` quando:

```
mean_advantage_oos > 0                     (il segno si conferma)
p_value_oos < oos_max_p                    (default 0.10)
```

Nessun termine di conteggio attivazioni entra nella condizione: il p-value
codifica già la numerosità campionaria, e `PromotionThresholds` non ha un
campo `min_oos_activations`. Una soglia non parametrizzabile di 10 attivazioni
(`_MIN_STATS_CASES`) esiste comunque, ma è una diagnostica separata e non
bloccante (`"OOS sample too small …"` in `diagnostics`), non un termine di
`passed`.

La conferma OOS **non è un gate di promozione**: una conferma mancata viene
registrata come diagnostica non bloccante (`OOS weak …` in `diagnostics`) e pesa
sul voto A–D. Il contratto passa comunque al Modulo 3 — Rule Discovery, con
walk-forward e meccanica reale degli ordini, è l'unico giudice economico.

---

## 4. Step 2 — Analisi della Struttura di Mercato

Prima di interpretare le misure degli Event Candidate, verificare che il mercato
abbia le proprietà strutturali compatibili con la famiglia di alpha attesa.
Questo step non seleziona né genera eventi — fornisce il **contesto interpretativo**
per capire perché certi candidati funzionano e in quali condizioni.

### 2.1 Hurst Exponent — il mercato è mean-reverting?

```python
def hurst_exponent(ts, min_lag=2, max_lag=100):
    """
    H < 0.5  → mean-reverting  → candidati oversold/overbought avranno lift positivo
    H = 0.5  → random walk     → nessun edge strutturale atteso
    H > 0.5  → trending        → candidati momentum avranno lift positivo
    """
    lags = range(min_lag, max_lag)
    tau  = [np.sqrt(np.std(np.subtract(ts[l:], ts[:-l]))) for l in lags]
    reg  = np.polyfit(np.log(lags), np.log(tau), 1)
    return reg[0] * 2.0
```

**Risultato su ADAUSDC 1H 2025:**

| Serie | H | Interpretazione |
|---|---|---|
| Prezzo close | **0.44** | Mean-reverting — i candidati oversold dovrebbero avere lift > 0 |
| Return 12h | **0.11** | Fortemente mean-reverting — inversione attesa entro 12–24h |

> H = 0.44 è il prerequisito strutturale che giustifica di promuovere
> Event Candidate della famiglia mean-reversion. Se H fosse > 0.55
> (trending), ci si aspetterebbe lift positivo dai candidati momentum,
> non da quelli oversold.

### 2.2 Autocorrelazione — a quale lag si inverte il mercato?

```python
rets = df['close_ret_12'].dropna()
for lag in [1, 2, 3, 6, 12, 24]:
    print(f"  lag={lag:2d}h:  ACF={rets.autocorr(lag=lag):+.4f}")
```

**Risultato su ADAUSDC 1H 2025:**

| Lag | ACF return 12h | Interpretazione |
|---|---|---|
| 1h | +0.9247 | Persistenza a brevissimo (inerziale) |
| 6h | +0.4859 | Momentum ancora presente |
| 12h | −0.0510 | Inversione debole inizia |
| 24h | −0.0819 | Anticorrelazione — inversione a 24h |

La struttura ACF è la **lettura interpretativa** dell'orizzonte derivato allo
Step 1: un `h*` derivato per massimo `|z_h|` dell'excess return è coerente con
l'orizzonte a cui si manifesta l'inversione. Se la derivazione restituisse `h*`
incompatibili con la struttura ACF (es. h* lunghi su un mercato che inverte a
6h), il contrasto è un segnale d'allarme da annotare nel contratto.

---

## 5. Step 3 — IC Measurement: Misurare il Potere Predittivo

Per ogni Event Candidate ricevuto da Event Discovery, Alpha Discovery calcola
l'**Information Coefficient** (IC) della feature continua sottostante rispetto
al forward return. L'IC misura se esiste una relazione monotona tra la feature
e i rendimenti futuri — indipendentemente dall'evento booleano specifico.

### 3.1 Formula dell'IC

```
IC = Spearman rank correlation(feature_t, fwd_return_{t+h})

IC < 0  → feature alta → return futuro basso (segnale mean-reversion)
IC > 0  → feature alta → return futuro alto  (segnale momentum)
|IC| > 0.03  → debole ma potenzialmente utile
|IC| > 0.05  → moderato
|IC| > 0.10  → forte (raro sui mercati finanziari)
```

### 3.2 Calcolo per gli Event Candidate ricevuti

```python
# Input: lista di Event Candidates da Event Discovery
# Ogni EC ha: event_id, expression, source_feature, n_activations, ...

from scipy.stats import spearmanr

ic_results = []
for ec in event_candidates:
    feature = ec['source_feature']    # feature continua sottostante
    sub = df[[feature, 'fwd_return_24']].dropna()
    ic, p = spearmanr(sub[feature], sub['fwd_return_24'])
    ic_results.append({
        'event_id': ec['event_id'],
        'expression': ec['expression'],
        'feature':  feature,
        'ic':       ic,
        'abs_ic':   abs(ic),
        'p_value':  p,
    })

# Ordina per |IC| decrescente
ic_df = pd.DataFrame(ic_results).sort_values('abs_ic', ascending=False)
```

**Esempio — Event Candidates da `close_rsi_25` su ADAUSDC 1H 2025:**

| Event Candidate | Feature sottostante | IC | p-value |
|---|---|---:|---:|
| `close_rsi_25 < 30.5` | `close_rsi_25` | −0.0316 | 0.0029 |
| `close_rsi_25 < 30.5 AND pr_96 < 0.10` | `close_rsi_25` | −0.0316 | 0.0029 |
| `zscore_close_rsi_25_96 < -1.5` | `close_rsi_25` | −0.0316 | 0.0029 |
| `pr_close_rsi_25_96 < 0.10` | `close_rsi_25` | +0.0014 | 0.8921 |

> **Nota importante:** Event Candidate che derivano dalla stessa feature sottostante
> hanno lo stesso IC — l'IC misura la feature continua, non l'evento booleano.
> La differenza tra candidati della stessa feature emerge alla Win Rate Analysis
> (Step 4), non qui. L'IC è utile per confrontare candidati di feature diverse.

### 3.3 IC rolling nel tempo — il segnale è stabile?

```python
window_bars = 60 * 24  # 60 giorni su timeframe 1H

rolling_ic = []
for i in range(window_bars, len(df)):
    sub = df.iloc[i-window_bars:i][[feature, 'fwd_return_24']].dropna()
    ic, _ = spearmanr(sub[feature], sub['fwd_return_24'])
    rolling_ic.append({'date': df['open_dt'].iloc[i], 'ic': ic})

# Segnale stabile  → IC mantiene stesso segno nel tempo
# Segnale instabile → IC cambia segno → alpha probabilmente illusorio
```

### 3.4 Soglia di ammissione

Gli Event Candidate la cui feature sottostante ha `|IC| < 0.02` e `p > 0.05`
sono marcati `ic.admitted=False` — la relazione tra feature e forward return è
troppo debole per essere considerata di per sé sufficiente. Questo non è un
gate: non blocca il candidato, ma aggiunge una diagnostica non bloccante
(`"IC weak …"`) al contratto. Il candidato prosegue comunque su Win Rate
Analysis, Regime Sensitivity e conferma OOS, ed è promuovibile come ogni
altro se la direzione risulta determinata — la soglia IC pesa solo sul voto
A–D finale, non sull'ammissione allo step successivo.

---

## 6. Step 4 — Win Rate Analysis: Quantificare l'Edge

Per ogni Event Candidate che ha superato la soglia IC, misurare il potere
predittivo dell'evento **binario** rispetto al target. Questo è il momento
in cui si misura il lift effettivo dell'evento specifico, al netto di tutti
i parametri scelti da Event Discovery (trasformazione, finestra, soglia).

### 4.1 Misure sull'evento binario

```python
def evaluate_event_candidate(kpi_table, event_mask, target_col, fwd_return_col, base_rate):
    """
    Calcola le misure di qualità dell'Event Candidate.
    event_mask: Serie booleana — True quando l'evento è attivo
    """
    active   = kpi_table.loc[event_mask, fwd_return_col].dropna()
    inactive = kpi_table.loc[~event_mask, fwd_return_col].dropna()

    win_rate  = kpi_table.loc[event_mask, target_col].mean()
    lift      = win_rate - base_rate
    fwd_mean  = active.mean()

    # Effect size
    pooled_std = np.sqrt((active.std()**2 + inactive.std()**2) / 2)
    cohens_d   = (active.mean() - inactive.mean()) / pooled_std

    # Significatività statistica
    t_stat, p_val = stats.ttest_ind(active, inactive, alternative='greater')

    return {
        'n_activations': int(event_mask.sum()),
        'win_rate':      round(win_rate, 4),
        'lift':          round(lift, 4),
        'fwd_mean':      round(fwd_mean, 4),
        'cohens_d':      round(cohens_d, 4),
        't_stat':        round(t_stat, 4),
        'p_value':       round(p_val, 6),
    }
```

### 4.2 Profilo della feature sottostante — analisi diagnostica

Alpha Discovery analizza la forma del win rate lungo l'intera distribuzione
della **feature continua sottostante** — non dell'evento già binarizzato.
Questa analisi è **puramente diagnostica**: non serve a modificare la soglia
(già fissata da Event Discovery) ma a capire la forma del segnale e
identificare potenziali alpha simmetrici.

> **Distinzione importante:** l'evento `close_rsi_25 < 30.5 AND pr_96 < 0.10`
> ha WR = 41.5%. L'analisi per decili sotto mostra la WR di **tutte le barre**
> in ciascun decile di RSI25, indipendentemente dal pctrank. Sono due cose
> diverse: la prima misura l'evento composto, la seconda mostra la struttura
> della feature continua sottostante.

```python
# Analisi sulla feature continua — non sull'evento
kpi_table['q'] = pd.qcut(
    kpi_table['close_rsi_25'], q=10,
    labels=False, duplicates='drop'
)
quantile_profile = kpi_table.groupby('q').agg(
    win_rate = ('target', 'mean'),
    n        = ('target', 'count'),
    rsi_mean = ('close_rsi_25', 'mean'),
)
```

**Risultati su close_rsi_25 — ADAUSDC 1H 2025:**

| Decile | RSI25 medio | WR barr. nel decile | Note |
|---|---:|---:|---|
| Q0 (p0–p10) | 26.8 | 28.0% | Zona RSI25 < 30.5 — l'evento aggiunge il filtro pctrank (+13.5pp di lift) |
| Q1–Q8 | 40–60 | 20–25% | Zona neutrale |
| Q9 (p90–p100) | 66.2 | 29.2% | Potenziale alpha momentum separato |

**Lettura della forma:**

| Forma | Descrizione | Implicazione |
|---|---|---|
| **U** | Q0 e Q9 entrambi alti | Due alpha distinti: mean-reversion e momentum |
| **L** | Solo Q0 alto | Mean-reversion pura |
| **J** | Solo Q9 alto | Momentum puro |
| **Piatta** | Nessuna variazione | Feature non predittiva — scartare |

> **Per close_rsi_25 su ADAUSDC:** forma a U debole. Il Q0 mostra WR=28%
> sulla feature raw — il filtro pctrank dell'evento porta questa WR a 41.5%,
> aggiungendo +13.5pp di lift selezionando i momenti dove il RSI è basso
> **anche** nel contesto recente. Il Q9 segnala un potenziale alpha momentum
> separato da documentare negli hints del contratto per sessioni future.

### 4.3 Soglie diagnostiche (non bloccanti)

Le soglie alimentano il voto A–D ma **non scartano** il candidato — ogni
violazione viene scritta in `diagnostics` sul contratto:

```
lift      >= 0.08    (almeno +8pp sopra il base rate)
cohens_d  >= 0.15    (effect size almeno piccolo)
p_value   <  0.05    (significatività statistica / FDR)
n_activations >= 10  (base statistica minima — sotto questa soglia il t-test
                      è numericamente inaffidabile a prescindere dal p-value;
                      stessa soglia applicata anche lato OOS)
```

Tutti i contratti con direzione determinata (long/short) passano al Modulo 3:
Rule Discovery, con la meccanica reale degli ordini, è l'unico giudice
economico. Solo i candidati senza vantaggio finito sulla griglia
(direzione indeterminata) restano `REJECTED`.

---

## 7. Step 5 — Regime Sensitivity Analysis

Un Event Candidate con buone misure aggregate potrebbe funzionare solo in
certi regimi di mercato. Prima di promuoverlo, misurare le sue performance
per regime usando la colonna `regime` già presente nella KPI Table —
prodotta dal **Market Context Module** all'inizio della sessione.

### 5.1 Leggere il regime dalla KPI Table

```python
# La colonna 'regime' è già calcolata dal Market Context Module
# Alpha Discovery la legge — non la ricalcola
regimes = kpi_table['regime'].cat.categories
# → ["STRONG_BEAR", "BEAR", "NEUTRAL", "BULL", "STRONG_BULL"]
```

### 5.2 Misure per regime

```python
for regime_label in regimes:
    regime_mask  = kpi_table['regime'] == regime_label
    ec_in_regime = event_mask & regime_mask
    if ec_in_regime.sum() < 10: continue

    ic_r, p_r = spearmanr(
        kpi_table.loc[regime_mask, source_feature],
        kpi_table.loc[regime_mask, 'fwd_return_24']
    )
    wr_r = kpi_table.loc[ec_in_regime, 'target'].mean()
    print(f"{regime_label}: IC={ic_r:+.4f} p={p_r:.4f}  WR={wr_r:.1%}")
```

**Risultati su proto-RI_01 per regime:**

| Regime | IC | p-value | WR evento | Classificazione |
|---|---:|---:|---:|---|
| STRONG_BEAR | −0.079 | 0.0003 | 53.5% | ✅ Strong |
| BEAR | −0.046 | 0.033 | 41.2% | ✅ Moderate |
| NEUTRAL | −0.038 | 0.044 | 34.8% | ✅ Moderate |
| **BULL** | −0.027 | **0.205** | **18.4%** | ❌ Negligible |
| **STRONG_BULL** | −0.021 | **0.312** | **12.5%** | ❌ Negligible |

### 5.3 Classificazione della regime-sensitivity

| Tipo | Criteri | Implicazione per il contratto |
|---|---|---|
| **Agnostic** | IC significativo in tutti i regimi | Deploy diretto |
| **Conditional** | IC significativo in 2–3 regimi su 5 | Deploy con Regime Filter |
| **Specific** | IC significativo in 1 solo regime | Deploy solo se regime identificabile in real-time |
| **Broken** | IC non significativo in nessun regime | Scartare |

> **Per proto-RI_01:** Conditional. Valido in STRONG_BEAR, BEAR, NEUTRAL.
> Debole in BULL e STRONG_BULL — il mercato in uptrend continuo assorbe
> il rimbalzo RSI senza inversione significativa.
> La classificazione viene scritta nel campo `regime_dependency.type`
> del contratto.

---

## 8. Step 6 — Alpha Scoring e Ranking

Quando più Event Candidate superano la soglia di promozione, è necessario
priorizarli. Il Composite Alpha Score combina le misure dei passi precedenti.

### 6.1 Formula

```python
def alpha_score(ic_abs, lift, cohens_d, z_star, regime_breadth,
                statistically_weak, oos_passed):
    """
    ic_abs:         |IC| della feature sottostante
    lift:           WR_evento - base_rate  (es. 0.18 = +18pp)
    cohens_d:       effect size dell'evento binario (FIRMATO)
    z_star:         z_h* — excess standardizzato dal null a rotazione (edge/noise)
    regime_breadth: frazione dei regimi con IC significativo [0, 1]
    """
    # Normalizzazione su valori tipici crypto 1H
    ic_norm   = min(ic_abs / 0.10, 1.0)
    lift_norm = min(lift   / 0.30, 1.0)
    d_norm    = clip(cohens_d / 0.80, -1.0, 1.0)   # FIRMATO: d<0 penalizza
    z_norm    = min(abs(z_star) / 3.0, 1.0)        # qualità del segnale (edge/noise)
    breadth_norm = regime_breadth                  # cade se non c'è regime

    weights = [0.20, 0.25, 0.15, 0.25, 0.15]       # (ic, lift, d, z, breadth)
    score = weighted_average(weights, [ic_norm, lift_norm, d_norm, z_norm, breadth_norm])

    # Aggiustamenti di robustezza statistica
    if statistically_weak:        # h* fuori dal set BH-significativo H_sig
        score *= statistically_weak_penalty   # default 0.6
    if oos_passed:                # conferma out-of-sample superata
        score += oos_bonus        # default 0.05
    return clip(score, 0.0, 1.0)
```

Tre correzioni rispetto alla versione precedente (issue #91):

- **`cohens_d` firmato**: un effect size negativo (gruppo condizionato *peggiore*
  del background) ora **penalizza** lo score invece di essere azzerato a neutro.
- **`|z*|` come componente**: la z all'orizzonte scelto (excess standardizzato dal
  null a rotazione) è la misura più diretta della qualità del segnale e pesa nello score.
- **Penalità `statistically_weak`**: se `h*` non è nel set BH-significativo, lo
  score è moltiplicato per `statistically_weak_penalty` — un orizzonte scelto per
  il bias di selezione che il controllo FDR dovrebbe contenere non può graduare alto.
- **Bonus OOS**: una conferma out-of-sample superata aggiunge `oos_bonus`, separando
  gli edge confermati da quelli non confermati.

### 6.2 Griglia di prioritizzazione

| Grade | Score | Lettura |
|---|---|---|
| **A** | ≥ 0.75 | Evidenza forte — priorità alta in Rule Discovery |
| **B** | 0.50–0.74 | Evidenza solida — priorità media |
| **C** | 0.25–0.49 | Evidenza moderata — esplorare con cautela |
| **D** | < 0.25 | Evidenza debole — comunque consegnato al Modulo 3, bassa priorità |

Il voto **non è un gate**: tutti i contratti A–D vengono consegnati a Rule
Discovery, che li ordina per priorità e li giudica economicamente.

**Esempio — proto-RI_01:**

```
ic_abs = 0.032   → ic_norm = 0.32
lift   = 0.180   → lift_norm = 0.60
cohens_d = 0.394 → d_norm = 0.49
z_star = 2.10    → z_norm = 0.70
regime_breadth = 0.75 (3/4 regimi significativi)

base = 0.20×0.32 + 0.25×0.60 + 0.15×0.49 + 0.25×0.70 + 0.15×0.75 = 0.575
statistically_weak = False  → nessuna penalità
oos_passed = True           → +0.05
Score = 0.575 + 0.05 = 0.625 → Grade B
```

---

## 9. Step 7 — Compilare l'Alpha Contract

Raccogliere le misure degli step precedenti e compilare il contratto nel formato
definito nella Sezione 2. Il contratto referenzia **l'Event Candidate ID esatto**
ricevuto da Event Discovery — non crea nuove espressioni, non modifica soglie.

### Checklist di compilazione

- [ ] `event_candidate_id` copiato esattamente da Event Discovery
- [ ] `event_expression` copiata esattamente — nessuna modifica alle soglie
- [ ] `derived_target` compilato (h*, sell_pct, direction, base_rate, profili per h)
- [ ] `oos_validation` compilato — diagnostica non bloccante per il voto A–D
- [ ] `description` in forma narrativa
- [ ] `economic_rationale` con controparte identificata
- [ ] `underlying_feature.ic` con p-value
- [ ] `event_stats` (WR, lift, Cohen's d, p-value, n_activations)
- [ ] `regime_analysis` per ogni regime testato
- [ ] `regime_dependency.type` classificato
- [ ] `rule_discovery_hints` compilati con range di parametri
- [ ] `alpha_score` calcolato e grade assegnato
- [ ] `status` = "HYPOTHESIS"

---

## 10. Step 8 — Handoff e Risposta di Rule Discovery

### Il protocollo di handoff

```
Alpha Discovery:
  → Compila Alpha Contract
  → status = "HYPOTHESIS"
  → Passa a Rule Discovery

Rule Discovery:
  → Legge l'Alpha Contract
  → Esegue la Rule Discovery Pipeline
  → Compila rule_discovery_response nel contratto
  → Restituisce con status finale
```

### Formato della risposta di Rule Discovery

```yaml
rule_discovery_response:
  date:    "2026-05-23"
  verdict: "EDGE"      # EDGE | NON-EDGE | PARTIAL-EDGE

  # Solo se verdict = EDGE o PARTIAL-EDGE
  validated_rule:
    expression:      "close_rsi_25 < 30.5 AND pr_close_rsi_25_96 < 0.10"
    buy_type:        "limit"
    buy_drop_pct:    0.010
    sell_pct:        0.040
    target_h:        24
    fee:             0.002

  backtest_results:
    profit_factor:     3.17
    win_rate_pct:      0.814
    total_trades:      102
    expectancy_pct:    0.0155
    zero_months:       0

  statistical_validation:
    ttest_winrate_p:  0.0012
    deflated_sharpe:  1.31

  regime_constraints:
    deploy_in:   ["bear_correction", "neutral", "mixed"]
    avoid_in:    ["uptrend_continuous"]

  # Solo se verdict = NON-EDGE
  rejection_reasons: null      # solo cause bloccanti — vuoto se promosso
  diagnostics: null            # osservazioni non bloccanti che pesano sul grade

status: "VALIDATED"
```

### Verdetti possibili

**EDGE** — regola operazionalmente valida. PF ≥ 2, WR ≥ 70%, significatività statistica, distribuzione accettabile.

**PARTIAL-EDGE** — funziona con limitazioni. PF 1.5–2.0, o mesi vuoti, o instabilità parametrica. Deploy con vincoli espliciti.

**NON-EDGE** — il backtest non conferma l'alpha. Motivi tipici: fee troppo alte, fill rate basso, PF < 1.5 nonostante IC significativo. L'IC misura una relazione, non l'operabilità — il gap è normale.

---

## 11. Esempio Concreto: Valutazione di proto-RI_01

Traccia passo-passo di come Alpha Discovery riceve e valuta il candidato
`EVT-close_rsi_25-ID×PR-P105-W096-P010`, che diventerà la base di RI_01.

### Input ricevuto da Event Discovery

```yaml
event_id:    "EVT-close_rsi_25-ID×PR-P105-W096-P010"
expression:  "close_rsi_25 < 30.5 AND pr_close_rsi_25_96 < 0.10"
n_activations: 329
n_months:    12
zero_months: 0
mean_tpm:    27.4
consistency_gate: PASS
```

### Step 1 — Derivazione del target (in-sample)

```
Griglia orizzonti: 1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48
  (griglia illustrativa custom di questo esempio, non il default
  session-resolved attuale per 1H — vedi §1.2)
Δ_h = μ_cond_h − μ_base_h  (excess log-return);  z_h = Δ_h / σ_null,h  (null a rotazione)
score(h) = |z_h|  massimo a h = 3  →  h* = 3
Δ_3 = +0.50%  →  direction = long   (segno dell'excess, drift escluso)
sell_pct = mediana MFE(3h) barre attive IS = 0.042   (quantile configurabile)
base_rate a (3, 0.042, long) = 23.5%   (in-sample)
```

### Step 2 — Struttura di mercato

```
H(prezzo) = 0.44 → mean-reverting → candidati oversold attesi con lift > 0 ✅
ACF lag=24h: -0.0819 → inversione attesa a 24h ✅
Contesto compatibile con la famiglia mean-reversion dell'evento ricevuto.
```

### Step 3 — IC Measurement

```
Feature sottostante: close_rsi_25
IC vs fwd_return_24h = -0.0316
p-value = 0.0029  (**) → significativo
IC rolling: stabile, segno negativo costante in tutti i 12 mesi

→ Evento supera la soglia IC (|IC| = 0.032 > 0.02)
```

### Step 4 — Win Rate Analysis

```
Evento: close_rsi_25 < 30.5 AND pr_close_rsi_25_96 < 0.10
N attivazioni:  329
Win rate:       41.5%
Lift:           +18.0pp vs base rate 23.5%
Cohen's d:      0.394
t-stat:         5.34
p-value:        0.000004

Profilo curva win rate (close_rsi_25 per decili):
  Q0 (RSI~34): WR=28.0% → lift=+4.5pp   (evento individuale debole)
  Q9 (RSI~66): WR=29.2% → lift=+5.7pp   (potenziale alpha momentum separato)
  Forma a U → segnalato per future sessioni di discovery

→ Nessuna diagnostica: lift 18pp >> soglia 8pp, Cohen's d = 0.394 >> 0.15
```

### Step 5 — Regime Sensitivity

```
Q1 (bear):    IC=-0.079  p=0.0003  WR=53.5%  → Strong ✅
Q2 (mixed):   IC=-0.046  p=0.033   WR=41.2%  → Moderate ✅
Q3 (uptrend): IC=-0.027  p=0.205   WR=12.5%  → Negligible ❌
Q4 (bear):    IC=-0.077  p=0.0003  WR=37.1%  → Strong ✅

→ Regime-conditional: valido in 3/4 regimi
→ Esclusione raccomandata: uptrend continuo
```

### Step 6 — Score

```
Score = 0.68 → Grade B
→ Priorità media → Alpha Contract compilato con nota di regime
```

### Step 7 — Alpha Contract compilato

```yaml
alpha_id:         "ALPHA-ADAUSDC-1H-250101-003"
event_candidate_id: "EVT-close_rsi_25-ID×PR-P105-W096-P010"
event_expression:  "close_rsi_25 < 30.5 AND pr_close_rsi_25_96 < 0.10"
status:           "HYPOTHESIS"
→ inviato a Rule Discovery
```

### Step 8 — Risposta di Rule Discovery

```
verdict:       EDGE
PF:            3.17   WR: 81.4%   T: 102   zero_months: 0
DSR:           1.31   (edge reale dopo correzione multiple testing)
status:        VALIDATED → deploy in Strategist
```

---

## 12. Step 9 — Composizione guidata dal grado (two-pass, issue #254 Fase 8)

Nella pipeline single-pass descritta negli step 1-8 sopra, la lista di
`EventCandidate` che Alpha Discovery riceve è fissa — prodotta una volta dal
Modulo 1 (composizione AND strutturale inclusa, se `max_and_components>1`).
**Il percorso di default di `forge()`** (`two_pass_composition=True`,
default dalla Fase 8) inserisce invece uno stadio di composizione *tra* due
passate indipendenti di Alpha Discovery:

```
Modulo 1 (1D-only, max_and_components<=1)
  │
  ▼
Alpha Discovery — PASSATA 1 (grading)     ← esegue gli step 1-8 sopra
  │  assegna un voto A-D a ogni candidato 1D (Step 6, composite score)
  ▼
forgedge.composition.grade_guided_compose()
  │  accoppia/mette in tripla i candidati per VOTO (non per struttura)
  │  candidati composti: event_id nuovi, nessun voto/target ereditato
  ▼
Alpha Discovery — PASSATA 2 (valutazione)  ← esegue di nuovo gli step 1-8,
  │                                            da zero, sul pool pooled
  ▼
Modulo 3 (Rule Discovery) — opera solo sull'output della PASSATA 2
```

### Perché il grado è un criterio di pairing migliore della struttura

Il criterio di pairing strutturale del Modulo 1 (tpm, dispersione,
`transform_key`) non ha alcuna informazione sul ritorno futuro — non può
averla, essendo Event Discovery returns-blind per invariante. Il voto A-D
della Passata 1, al contrario, incorpora già l'evidenza statistica
sull'edge di ciascun candidato (IC, lift, Cohen's d, significatività
OOS — Step 6). L'esperimento originale dell'issue (AMZN 1D) ha misurato la
differenza: pairing strutturale → 256 candidati composti, 5 PARTIAL-EDGE/
EDGE (1,95%); pairing per voto sugli stessi dati → ~1400+ candidati, 122
(~8-9%), con il primo attraversamento della soglia di significatività del
null di rotazione (p=0,0497) osservato in tutta la sessione. La
correlazione strutturale (phi) tra le serie di attivazione si è rivelata un
pessimo proxy della qualità economica di una coppia.

### Schema di pairing

```python
from forgedge.composition import GradePairingConfig, grade_guided_compose

composed = grade_guided_compose(
    candidates,   # pool EventCandidate della Passata 1 (1D)
    contracts,     # pool AlphaContract della Passata 1 (stessi candidati, votati)
    timestamps,
    GradePairingConfig(
        max_components=2,        # 3 compone anche triple (issue #254 Fase 4)
        adjacency={"A": ("A","B"), "B": ("B","C"), "C": ("C","D")},  # default
        per_stratum_pair_cap=100,
        include_singles_in_pass2=True,
    ),
    gate,          # lo stesso ConsistencyGate che le coppie/triple devono superare
)
```

Stesso grado per primo (`A_same`, `B_same`, ...), poi grado adiacente via
uno schema radice+partner (default `A<->{A,B}`, `B<->{B,C}`, `C<->{C,D}` —
`D` non è mai radice, raggiunto solo come partner di `C`). `X_same` si compone
solo se `X` compare nella propria riga di `adjacency`: `D_same` è quindi spento
di default e si riattiva con `"D": ("D",)` (issue #325). Il terzo
componente di una tripla è vincolato dal grado *radice* della coppia seme
(il migliore, alfabeticamente, dei due), via la stessa relazione di
adiacenza. `per_stratum_pair_cap`/`per_stratum_triple_cap` garantiscono a
ogni strato di grado presente nel pool una rappresentazione minima,
interlacciata round-robin — non un tetto rigido — così la sola coppia di
uno strato piccolo non viene scavalcata da uno strato molto più grande
prima che il cap condiviso sia raggiunto. Riusa gli hook pluggable di
`ANDComposer.compose()` (issue #254 Fase 1) invece di reimplementare
pairing o gate.

**Corretto in un secondo momento (issue #254, fix di copertura e
determinismo, `docs/analysis/exhaustive_and_composition_coverage_proposal.md`).**
La prima implementazione faceva **un'unica chiamata condivisa** a
`compose()` sull'intero pool con uno `stratify_fn` che chiave ogni coppia
per strato di grado, budget complessivo `n_strata x per_stratum_pair_cap`.
Misurato su DAX 1H, questo approccio aveva due problemi reali: (1) **non
determinismo cross-processo** — l'ordine del pool in ingresso dipendeva
dall'iterazione di `set()` di `FeatureGenerator` con hash randomizzato per
processo (vedi pitfall #24 della skill `forgedge`), e lo shuffle a seed
fisso di `ANDComposer` riproduce lo stesso risultato solo a parità di
ordine del pool — due run identiche producevano quindi una regola composta
diversa per il solo riavvio del processo; (2) **sotto-copertura severa**
(~0.01%) dello spazio di coppie ammissibili sotto il cap condiviso, con
rischio di collasso della diversità (16% contro 49% di copertura di coppie
di feature distinte misurata) se un ranking per merito avesse sostituito lo
shuffle. La correzione ora esegue **una chiamata `ANDComposer.compose()`
indipendente per ogni strato di grado**, ciascuna con il proprio budget
(limitato solo da `exhaustive_safety_cap`, default 20.000, per gli strati
radicati solo sui gradi A/B — su crypto 1H `B×B` lo raggiunge; `per_stratum_pair_cap` per tutti gli altri), e
ordina il pool di candidati per una chiave canonica prima di processarlo,
rimuovendo del tutto la dipendenza dall'ordine cross-processo. Per
`max_components=3`, il pool di uno strato same-grade viene esteso a
includere anche il grado adiacente della radice (necessario perché la
ricerca del terzo componente di `ANDComposer` guarda solo dentro il pool
passato a quella chiamata), con un passaggio finale di deduplicazione a
guardia della possibilità che la stessa tripla venga trovata
indipendentemente da due chiamate di strato diverse. La firma di
`grade_guided_compose()` non è cambiata — l'orchestrazione two-pass di
`forge()` non è toccata da questa correzione.

### Cosa arriva al Modulo 3

`GradePairingConfig.include_singles_in_pass2=True` (default) raggruppa i
candidati 1D originali insieme a quelli composti per la Passata 2 —
replicando il comportamento storico implicito del Modulo 1
(`all_passing = passing_single + passing_composed`). `forge()` ribinda sia
`candidates` sia `alpha_candidates` all'output pooled della Passata 2
*prima* che girino il ledger delle ipotesi, il null di rotazione e il
Modulo 3 — un contratto composto che viene promosso raggiunge quindi il
Modulo 3 esattamente come farebbe un contratto a evento singolo.
`ForgeResult.grading_candidates`/`.grading_contracts` mantengono
disponibili per audit gli artefatti pre-composizione della Passata 1;
`ForgeResult.composition_timing` riporta il costo in wall-clock di ogni
stadio (misurato: +44%-75% di tempo totale rispetto al single-pass su
scala 1D realistica, dominato dalla ricerca di composizione stessa —
40-59% del costo specifico del two-pass — non dalla passata di grading
extra, ~20-29%).

Passa `forge(two_pass_composition=False)` per tornare esattamente al
percorso single-pass descritto negli step 1-8: nessuna Passata 1 separata,
Alpha Discovery gira una sola volta sui candidati che il Modulo 1 stesso ha
già composto (se `max_and_components>1`). `TargetOptimizer` non è toccato
in nessun caso — compone gli atomi prima che sia visto un ritorno
qualsiasi e non può quindi usare strutturalmente il composer guidato dal
grado.

## 13. Step 10 — Etichettatura di allineamento al mercato e via di promozione AUC (idea B/C)

> Fonte: `docs/analysis/ranged_tpm_and_market_alignment_proposal.md` §3-§4
> (formule congelate dopo validazione empirica su ADA/BTC/EURUSD/DAX).
> Attivo di default — non un flag opt-in — da quando è stato implementato.

Lo Step 1 (§3) sceglie `h*` per `argmax|z_h|` e testa la sola
significatività BH-FDR *a un orizzonte alla volta* (`h_sig`). Un edge reale
ma diffuso su tutta la griglia — nessun singolo orizzonte individualmente
significativo, ma un effetto integrato genuino — viene perso da questo
test esattamente come un picco isolato ma rumoroso a un solo orizzonte lo
supererebbe per caso. Le due idee qui sotto rispondono a questo senza
toccare `lift`, il voto, o `promoted_contracts()` — sono diagnostici di
*come* e *cosa tipo di* edge è stato trovato, calcolati per **ogni**
candidato indipendentemente dal fatto che una direzione sia mai stata
assegnata.

### Stadio (a) — significatività sull'intera griglia (idea B, prima metà)

Non un confronto di magnitudine ma un test di significatività che riusa
l'infrastruttura del rotation-null già esistente (`_rotation_null`, la
stessa matrice `null[shift, h]` che alimenta `h_sig`):

```
w = pesi trapezoidali sulla griglia reale (rispetta spaziature non uniformi)
rate_h = Δ_h / h                                    # tasso per-barra, MAI Δ_h grezzo
AUC_Δ = Σ_i w_i · rate_{h_i}
p_auc = (1 + #{|AUC^(shift)| >= |AUC_Δ|}) / (1 + n_shift_validi)

auc_significant = p_auc < PromotionThresholds.auc_max_p   # default 0.10
```

**Perché il tasso per-barra e non `Δ_h` cumulato — una falsa partenza
trovata due volte durante la validazione (§3.4/§3.9 del documento
sorgente).** `Δ_h` è cumulato su una finestra di `h` barre: qualunque edge
persistente ma *costante per barra* mostra `Δ_h` crescente con `h` per
pura aritmetica del log-return cumulato — non perché il fenomeno sia
davvero trend-following. La prima stesura, che integrava `Δ_h` grezzo,
etichettava quasi ogni edge genuino come momentum (40% dei casi dominati
dall'ultimo orizzonte scansionato) e sceglieva un `h*` sistematicamente al
bordo della griglia sul gruppo "solo AUC" (43%). Dividere per `h` (esatto
in log-space) elimina l'artefatto quasi del tutto (10.7% al bordo, `h*`
mediano 5 invece di 10).

Scartata la combinazione alla Fisher dei `p_value_by_h` esistenti come
alternativa più economica: i p-value per-orizzonte sono correlati tra loro
(orizzonti vicini condividono finestre sovrapposte), quindi Fisher li
tratterebbe come indipendenti quando non lo sono, sovrastimando la
significatività. Costruire la nulla sulla statistica già aggregata (come
sopra) preserva automaticamente quella correlazione.

### Rafforzamento OR della promozione — `promotion_route`

`_derive_target` (`discovery.py`) calcola comunque `h*`, `direction` e
`sell_pct` per ogni candidato — la clausola che oggi li scarta guadagna una
sola condizione OR in più:

```python
undetermined = (
    not isfinite(adv) or adv == 0.0
    or not isfinite(z_star) or abs(z_star) < min_direction_t
    or (require_significant_direction and statistically_weak and not auc_significant)
)
```

`direction`/`sell_pct` non richiedono una nuova derivazione — escono dallo
stesso codice già eseguito oggi, semplicemente non più scartati quando lo
stadio (a) trova un edge che il BH-FDR a un orizzonte solo non vedeva.
`AlphaContract.promotion_route` registra **quale** verifica ha promosso la
regola (costo zero — combinazione booleana di due valori già calcolati):

```python
promotion_route: Literal["z_score", "auc", "both"] | None
# "z_score" — solo BH-FDR (h_sig non vuoto), h* da argmax|z_h| (invariato)
# "auc"     — solo lo stadio (a) (h_sig vuoto, p_auc significativo)
# "both"    — entrambi i test superati
# None      — nessuno dei due (o direction=="undetermined")
```

Per la via `"auc"` da sola, `h*` **non** viene da `argmax|z_h|`: quel
profilo è per costruzione piatto e diffuso (z moderati ovunque, mai un
picco), quindi l'argmax vince per un margine spesso minimo e può cadere su
un punto poco rappresentativo. Viene usata invece una regola "elbow" — il
primo orizzonte dove il tasso marginale smette di muoversi nella direzione
del trend integrato:

```
marginal_1 = Δ_h1 / h1
marginal_i = (Δ_hi - Δ_h(i-1)) / (hi - h(i-1))      # eccesso nelle sole barre aggiuntive
h*_elbow = h(i-1) al primo i con segno(AUC_Δ)·marginal_i <= 0
         = ultimo orizzonte della griglia se non si annulla mai (boundary_monotone)
```

Due raffinamenti di questa regola sono stati validati e scartati
esplicitamente (non nascosti): un conteggio "due marginali consecutivi"
(mutuato dall'idea C sotto) fa collassare quasi tutto al bordo su griglie
corte (82.2% contro il 28.9% della regola grezza sul gruppo "solo AUC");
una soglia di materialità sul rumore del marginale nullo esplode ancora
peggio (74.8% a soglia=1.0) perché differenziare due cumulate consecutive
amplifica la varianza oltre quanto un solo sigma di rumore possa filtrare.
Resta in vigore la regola grezza a un solo marginale, con il rischio
residuo noto e documentato (un singolo calo isolato poi recuperato può
fermare la regola troppo presto).

### Stadio (b) — natura del profilo (idea B, seconda metà)

Calcolato **solo** quando lo stadio (a) è significativo:

```
rho = spearman(h, (segno_direction · Δ_h) / h)    # tasso per-barra, come sopra

rho > rho_momentum_threshold   → "momentum-aligned"        (default soglia 0.5)
rho < -rho_momentum_threshold  → "mean-reversion-aligned"
altrimenti                     → "idiosyncratic"
```

`AlphaContract.nature` (`Literal["momentum-aligned", "mean-reversion-aligned", "idiosyncratic", "non_significativo"]`,
default `"non_significativo"` — sempre il valore sulla via `"z_score"` da
sola, per costruzione, dato che lì lo stadio (a) non è mai stato testato
come significativo).

### Idea C — diagnostica di sufficienza della griglia, unificata

Tutto il necessario per rispondere a "`h*` è ancorato al bordo della
griglia per un motivo che regge, o è a un picco interno genuino?" è già
esposto su `derived_target.score_by_h` — nessun dato nuovo. Il confronto va
fatto contro il massimo degli orizzonti con punteggio **finito** (un
orizzonte scartato per attivazioni valide insufficienti ha punteggio `NaN`
ed esce dall'`argmax` comunque):

```python
horizons_validi = sorted(h for h, s in derived_target.score_by_h.items() if isfinite(s))
al_bordo = h_star == horizons_validi[-1]
```

Un confronto a un solo passo è rumoroso — servono almeno due incrementi
consecutivi di `|z_h|` avvicinandosi al bordo per dichiarare alta
confidenza (`bordo_in_salita`); un solo incremento resta `bordo_ambiguo`;
meno di tre orizzonti validi dà `bordo_grid_troppo_corta`; nessun incremento
dà `bordo_plateau`. Questi quattro stati fini restano disponibili come
stringhe in `AlphaContract.diagnostics`
(`"horizon_at_grid_boundary_climbing"`/`"horizon_at_grid_boundary_ambiguous"`)
per chi vuole la granularità originale sulla sola via `"z_score"`/`"both"`.

**Unificazione con le due vie di promozione.** `promotion_route` dice quale
diagnostica applicare, senza doverlo dedurre da `h_sig`/`p_auc` a valle:

```python
if contract.promotion_route in ("z_score", "both"):
    stato = diagnostica_su_score_by_h(derived_target)        # sopra, invariata
else:  # "auc"
    stato = "bordo_in_salita" if h_elbow_status == "boundary_monotone" else "interno"
    # nessun ricalcolo: è già un sottoprodotto della scelta di h* via elbow
```

`"both"` usa la diagnostica su `score_by_h` perché su quel percorso `h*`
resta `argmax|z_h|` — la domanda "la griglia è abbastanza lunga?" va posta
sulla stessa quantità con cui `h*` è stato scelto. La regola elbow a un
solo marginale non distingue i quattro stati fini sulla via `"auc"` — solo
`AlphaContract.horizon_at_boundary` (booleano) è disponibile lì.

**Disegno finale: tre campi ortogonali, non una gerarchia.**
`AlphaContract.nature`/`.horizon_at_boundary`/`.promotion_route` sono
indipendenti — una regola può essere `nature="momentum-aligned",
horizon_at_boundary=True, promotion_route="auc"` (il caso da manuale: un
trend-follower ancora in corsa, trovato proprio dal test che non richiede
un picco isolato) senza che nessun campo scavalchi l'altro. La prima
stesura di questa proposta immaginava il bordo come un segnale di
**sfiducia** verso `nature` — la validazione su ADA e, soprattutto, DAX
(l'asset scelto apposta per un campione di momentum non trascurabile) ha
mostrato l'opposto: **tra le regole di ciascuna etichetta**, il momentum ha
sistematicamente il tasso di bordo più alto (60.0% su ADA n=5, 35.5% su
DAX n=31), il mean-reversion il più basso (11.2% / 8.7%) — coerente con
l'intuizione che un vero trend-follower, per natura, non ha ancora smesso
di crescere quando la griglia finisce. Declassare l'etichetta al bordo
cancellerebbe l'informazione più utile, non del rumore.

### Verificato

`forge_preset("balanced", timeframe="1D")` sul fixture ADA di riferimento,
pipeline `forge()` di default completa (issue #254 two-pass incluso, 2162
contratti totali):

```python
from collections import Counter
route = Counter(c.promotion_route for c in result.contracts)
# {None: 1643, 'both': 313, 'z_score': 145, 'auc': 61}

nature = Counter(c.derived_target.nature for c in result.contracts if c.promotion_route)
# {'mean-reversion-aligned': 284, 'non_significativo': 145,   # == i 145 "z_score"-only
#  'idiosyncratic': 75, 'momentum-aligned': 15}               # 284+75+15 == 313+61

#   both     n=313  h* mediano=2  tasso horizon_at_boundary=15.3%
#   z_score  n=145  h* mediano=2  tasso horizon_at_boundary=16.6%
#   auc      n=61   h* mediano=5  tasso horizon_at_boundary=23.0%
```

I 61 contratti sulla via `"auc"` da sola sono esattamente quelli che
`require_significant_direction=False` avrebbe lasciato `"undetermined"`
prima di questa idea — un cambio di comportamento di default reale, non
solo un nuovo campo diagnostico da ignorare.

## 14. Generalizzazione ad Altri Ticker

### Cosa cambia per ogni asset

| Elemento | Trasferibile | Da ricalcolare |
|---|---|---|
| Struttura della pipeline | ✅ Identica | — |
| Formula IC e win rate analysis | ✅ Identica | — |
| Formato Alpha Contract | ✅ Identico | — |
| Base rate del target | ❌ | Dipende da volatilità e sell_pct dell'asset |
| H (Hurst exponent) | ❌ | Verificare compatibilità con la famiglia alpha |
| Parametri hints per Rule Discovery | ❌ | Dipendono da spread e volatilità dell'asset |

> **Nota:** Alpha Discovery non calibra soglie — quelle sono già fissate
> da Event Discovery e vengono ereditate nell'Alpha Contract senza modifica.
> Se per un nuovo asset gli Event Candidate ricevuti producono zero attivazioni
> o lift nullo, il problema è a monte: occorre avviare una nuova sessione FORGE
> su quel ticker, in modo che Event Discovery rigeneri il catalogo di eventi
> sulla distribuzione specifica dell'asset.

---

## 15. Anti-pattern e Falsi Alpha

### ❌ Modificare le soglie degli Event Candidate

```
SBAGLIATO: l'IC su close_rsi_25 suggerisce che 32 funziona meglio di 30.5
           → Alpha Discovery aggiusta la soglia a 32

CORRETTO:  Alpha Discovery misura il lift dell'evento ricevuto (soglia 30.5)
           e lo riporta nel contratto invariato.
           Se si vuole esplorare la soglia 32, bisogna tornare a Event Discovery
           e aggiungere p12 al Threshold Catalog — così viene generato
           un nuovo Event Candidate distinto da valutare in una nuova sessione.
```

### ❌ Generare nuove combinazioni AND in Alpha Discovery

```
SBAGLIATO: Alpha Discovery vede che close_rsi_25 e ema_ratio hanno entrambi
           IC significativo → combina i due eventi in un nuovo AND
           direttamente in questa sessione

CORRETTO:  Alpha Discovery documenta l'osservazione negli hints del contratto:
           "i candidati RSI e EMA hanno entrambi lift positivo —
           valutare la composizione AND in una sessione futura".
           La sessione successiva di Event Discovery può includere
           esplicitamente questa combinazione nel catalogo di AND Composition.
           Alpha Discovery poi valuta i candidati composti quando li riceve.
```

> **Nota (issue #254 Fase 8).** Questo anti-pattern vieta una decisione *ad
> hoc*: una sessione di Alpha Discovery che, ispezionando i propri stessi
> risultati IC, decide al volo quali coppie combinare e le ricicla nella
> stessa passata — un cortocircuito che confonderebbe target derivato e
> criterio di selezione. Il percorso di default di `forge()` (`two_pass_
> composition=True`) **non** fa questo: è uno stadio architetturale
> separato e sistematico (vedi Step 8 più sotto) — accoppia *ogni* coppia
> di candidati ammissibile per grado, secondo uno schema fisso
> (`GradePairingConfig.adjacency`), non solo quelle che una prima
> ispezione manuale segnalerebbe come promettenti; e ogni candidato
> composto viene ri-valutato **da zero** da una seconda passata
> indipendente di Alpha Discovery, con un `event_id` nuovo, senza ereditare
> voto o target dai costituenti — esattamente il "valutare i candidati
> composti quando li riceve" della colonna CORRETTO sopra, solo con la
> generazione dei candidati composti spostata in uno stadio dedicato tra le
> due passate invece che in una sessione futura di Event Discovery.

### ❌ Look-ahead bias nel target

```python
# SBAGLIATO
df['fwd_max'] = df['close'].rolling(24).max()   # include dati futuri!

# CORRETTO
df['fwd_max'] = df['close'].rolling(24).max().shift(-24)
```

### ❌ Confusione tra IC e operabilità

Un IC significativo non implica operabilità. Esempi di gap:

| IC significativo | Ma non operabile perché |
|---|---|
| IC = −0.04 su return 1h | Fee 0.4% > gain atteso per trade |
| IC = −0.06 su close_rsi_25 | Fill rate basso — il limite non viene eseguito |
| IC = −0.08 su N=15 trade | Coincidenza statistica — troppo pochi trade |

La distanza tra IC e operabilità è normale — è esattamente il compito di Rule Discovery colmarla.

### ❌ Overfitting per multiple testing

Alpha Discovery riceve da Event Discovery un numero elevato di Event Candidate —
potenzialmente 200 o più su un singolo asset. Testare ciascuno con soglia p < 0.05
senza correzione produce un numero atteso di falsi positivi pari a `N × 0.05`.
Con 200 candidati: circa 10 false promozioni anche in assenza di qualsiasi edge reale.

FORGE adotta il metodo **Benjamini-Hochberg (BH)** per controllare il
**False Discovery Rate (FDR)** — la proporzione attesa di falsi positivi
tra tutti i candidati promossi.

**Differenza rispetto a Bonferroni:**

| Metodo | Controllo | Effetto pratico |
|---|---|---|
| Bonferroni | FWER — probabilità di *almeno un* falso positivo | Molto conservativo — poche promozioni |
| Benjamini-Hochberg | FDR — proporzione di falsi positivi tra i promossi | Bilanciato — ammette al massimo `q%` di falsi |
| Soglia grezza p < 0.05 | Nessuno | ~5% dei test risulta positivo per caso |

**Come funziona BH:**

```python
def benjamini_hochberg(p_values, q):
    """
    p_values: lista di p-value ordinati per candidato
    q:        FDR target (es. 0.10 = max 10% falsi positivi tra i promossi)

    Restituisce: maschera booleana dei candidati da promuovere
    """
    m = len(p_values)
    sorted_idx = np.argsort(p_values)
    sorted_p   = np.array(p_values)[sorted_idx]

    # Soglia BH per ogni candidato: (i / m) × q
    bh_thresholds = (np.arange(1, m + 1) / m) * q

    # Trova il più grande i per cui p_i ≤ soglia_i
    below = sorted_p <= bh_thresholds
    if not below.any():
        return np.zeros(m, dtype=bool)

    cutoff = np.where(below)[0].max()
    promoted = np.zeros(m, dtype=bool)
    promoted[sorted_idx[:cutoff + 1]] = True
    return promoted
```

**Il parametro `q`:**

Il valore di `q` (FDR target) è una scelta metodologica che determina
quanti falsi positivi FORGE è disposto ad ammettere tra i candidati promossi.

| `q` | Significato | Profilo |
|---|---|---|
| 0.05 | Max 5% falsi tra i promossi | Conservativo — poche promozioni, alta affidabilità |
| 0.10 | Max 10% falsi tra i promossi | Bilanciato — standard nella letteratura statistica |
| 0.20 | Max 20% falsi tra i promossi | Permissivo — più output, più cautela richiesta all'utente |

> **Nota implementativa:** il valore di default di `q` e la possibilità
> di configurarlo come parametro verranno definiti durante la realizzazione
> del modulo. La scelta dipende dal profilo dell'utente target e dal numero
> medio di candidati che FORGE genera sul dataset di riferimento.

### ❌ Data snooping — derivare il target e valutarlo sugli stessi dati

La derivazione di `h*` per massima separazione è un'ottimizzazione sulla
griglia di orizzonti: valutarla sugli stessi dati che l'hanno selezionata
gonfia sistematicamente le misure (horizon snooping). Per questo lo split
IS/OOS è interno al modulo:

```
IN-SAMPLE  (train_ratio, default 70%):
    derivazione del target + IC, win rate, regime analysis, BH-FDR
OUT-OF-SAMPLE (coda temporale, 30%):
    mai toccato dalla derivazione → replay del target derivato
    → la promozione richiede oos_validation.passed = true
```

Rule Discovery effettua comunque la propria validazione finale con la
meccanica reale degli ordini — la conferma OOS di Alpha Discovery protegge
la *derivazione del target*, non sostituisce il backtest.

---

*Alpha Discovery Pipeline — FORGE — Feature-Oriented Rule Generation Engine · Versione 2.0 · Maggio 2026*
*Status: Draft · Parte di FORGE v1.0 · Dipendenze: Event Discovery Module v2.0*
