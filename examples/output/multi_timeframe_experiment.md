# Esperimento: KPI multi-timeframe (#310) su dati 1H

**Data esecuzione:** 2026-12-02
**Domanda:** aggiungere alla KPI Table colonne riaggregate da timeframe superiori
(`MultiTimeframeConfig`, censurate, `["4H", "1D"]`) produce regole migliori in hold-out,
e a che costo in tempo e memoria?

## 1. Configurazione

- Preset ranged, 4–10 eventi al mese; training fino al 2025-12-31, hold-out = 2026.
- Le regole selezionate sono rigiocate sul 2026 con i `BacktestParams` del training.
  Una regola sopravvive con almeno 2 episodi, `PF_episode >= 1` e, per `PF = inf`, almeno
  3 episodi vincenti. L'eccesso è calcolato contro un baseline *always-on* con gli stessi
  parametri (metodo di `1day_holdout_rules/report_v6_excess_return.md`).
- `forge(n_jobs=4)` su 4 core; picco di memoria = somma PSS di processo padre e worker.
- Indicatori MTF di default: EMA 9/25/96, RSI 14, BB 20, ret 1/3/12, vol 12 sul close;
  +24 colonne per 2 timeframe.
- Dati: candele 1H di DOGEUSDC e ADAUSDC (Binance), EURUSD e BTCEUR (`examples/data`).

## 2. Risultati

| Asset | KPI | Tempo (s) | Picco RAM (MB) | Eventi M1 | Gate M1 | Promossi M2 | Tradeable | … con colonne MTF | Sopravvissute 2026 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DOGEUSDC | base | 739 | 4.401 | 46.445 | 6.145 | 13.275 | 1.494 | — | 80 |
| DOGEUSDC | +4H,1D | 676 | 4.775 | 50.153 | 7.059 | 13.591 | 1.615 | 275 | 81 (17 MTF) |
| ADAUSDC | base | 618 | 2.717 | 46.445 | 6.095 | 7.502 | 304 | — | 111 |
| ADAUSDC | +4H,1D | 673 | 2.933 | 50.153 | 7.044 | 7.740 | 330 | 24 | 111 (2 MTF) |
| EURUSD | base | 212 | 4.153 | 47.475 | 8.905 | 2.261 | 0 | — | 0 |
| EURUSD | +4H,1D | 237 | 5.740 | 51.183 | 9.995 | 2.407 | 0 | — | 0 |
| BTCEUR | base | 75 | 2.543 | 47.475 | 7.082 | 892 | 0 | — | 0 |
| BTCEUR | +4H,1D | 86 | 3.051 | 50.874 | 7.906 | 932 | 0 | — | 0 |

DOGEUSDC: eccesso mediano sul baseline dei sopravvissuti 1,05 % senza MTF e 1,18 % con MTF.
Le 17 regole con colonne MTF hanno tutte eccesso positivo. Le colonne 4H entrano soprattutto
come primo componente di una composizione AND, per esempio
`delta_ratio_close_ema09_ema96_SUC4H_3 > 0.0054 AND pr_diffnorm_high_ema03_ema168_168 > 0.994`
(PF episodio 1,40 su 36 episodi, eccesso +2,2 %).

## 3. Lettura

- **Costo.** Le 24 colonne in più generano circa +8 % di eventi M1, +12–15 % di candidati
  oltre il gate e +3–6 % di contratti promossi. Il tempo cresce dello 0–15 %: su DOGE il run
  con MTF è stato più veloce, ma è rumore di M3/M4. La RAM sale dell'8–38 %; il +38 % è
  EURUSD, la storia più lunga con il gate più permissivo.
- **Beneficio.** Sulle crypto le colonne MTF ottengono spazio nel pool: 8–17 % delle regole
  tradeable le usano. In hold-out il numero di sopravvissuti però non cambia (80→81 e
  111→111): le regole MTF *sostituiscono* altre regole, non se ne aggiungono. Su EURUSD e
  BTCEUR nessuna configurazione produce regole tradeable con questo preset.
- **Conclusione.** Con `["4H", "1D"]` censurato la funzionalità è economica e non peggiora
  i risultati, ma su questi dati non li migliora in modo misurabile. Resta opt-in (default
  `None`). Il nuovo WARN `kpi_width_high` di `config_report` segnala le tabelle che
  superano 200 colonne numeriche: per esempio 4 timeframe con il set completo di indicatori
  arrivano a 552 colonne.

## 4. Confronto con main (senza multi-timeframe)

Il branch aggiunge solo il conteggio delle colonne in `PipelineContext.from_frame` e il
check `kpi_width_high`. Sugli stessi run:

| Asset | main: tempo / RAM | branch: tempo / RAM | Verdetti e regole |
|---|---|---|---|
| BTCEUR | 77,1 s / 2.351 MB | 74,5 s / 2.543 MB | identici |
| EURUSD | 212,4 s / 4.182 MB | 211,5 s / 4.153 MB | identici |

Le differenze rientrano nella variabilità tra run.

## 5. Pairing cross-timeframe (#311)

**Data esecuzione:** 2026-12-03. Stessa configurazione delle sezioni 1–2 (MTF censurato
`["4H", "1D"]`), con il pairing tra colonne base e colonne riaggregate attivo
(`cross_timeframe_pairing=True`, il default). Le coppie generate sono:

- stesso indicatore a qualsiasi periodo: `diffnorm`, più `ratio` sulle grandezze positive;
- `close` base contro le medie riaggregate (`spread_pct`);
- `close` base dentro le bande di Bollinger riaggregate (`bb_pct_b`).

Le feature derivate passano da 749 a 911 (+162, 81 per timeframe). Le righe "MTF" sono i
run della sezione 2.

| Asset | KPI | Tempo (s) | Picco RAM (MB) | Eventi M1 | Gate M1 | Promossi M2 | Tradeable (MTF / xtf) | Sopravvissute 2026 (xtf) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DOGEUSDC | MTF | 676 | 4.775 | 50.153 | 7.059 | 13.591 | 1.615 (275 / —) | 81 |
| DOGEUSDC | MTF + xtf | 866 | 5.503 | 66.839 | 9.230 | 14.484 | 1.769 (903 / 755) | **146 (80)** |
| ADAUSDC | MTF | 673 | 2.933 | 50.153 | 7.044 | 7.740 | 330 (24 / —) | 111 |
| ADAUSDC | MTF + xtf | 883 | 4.408 | 66.839 | 9.201 | 8.561 | 411 (172 / 154) | 109 (20) |
| EURUSD | MTF | 237 | 5.740 | 51.183 | 9.995 | 2.407 | 0 | 0 |
| EURUSD | MTF + xtf | 366 | 9.368 | 67.869 | 13.369 | 4.295 | 0 | 0 |
| BTCEUR | MTF | 86 | 3.051 | 50.874 | 7.906 | 932 | 0 | 0 |
| BTCEUR | MTF + xtf | 131 | 5.005 | 67.560 | 10.006 | 1.345 | 0 | 0 |

**Qualità dei sopravvissuti.** Tutti hanno eccesso positivo sul baseline *always-on*.

- **DOGEUSDC.** Eccesso mediano: 1,10 % per le regole xtf contro 1,08 % per le altre. Le
  80 regole xtf usano 26 feature cross-timeframe distinte; 66 sono `ratio` tra EMA 1H ed
  EMA 4H/1D. La più frequente è `ratio_close_ema168_ema09_xtf_SUC4H` (19 regole), per
  esempio `delta_ratio_close_ema168_ema09_xtf_SUC4H_12 < -0.0132 AND pr_ratio_high_ema03_ema168_168 > 0.994`
  (PF episodio 2,29 su 24 episodi, eccesso +3,7 %).
- **ADAUSDC.** Le 20 regole xtf, quasi tutte `ratio` EMA 1H / EMA 4H, hanno eccesso mediano
  1,01 % contro 0,96 % delle altre. Il totale dei sopravvissuti non cambia (111→109).

I due EDGE su DOGE usano `diffnorm_close_ret24_ret03_xtf_SUC1D`. In hold-out **non
sopravvivono** (PF episodio 0,63 e 0,62).

**Costo.** Circa +33 % di eventi M1 rispetto al solo MTF (≈ 850 eventi per colonna
riaggregata invece di 150), tempo +28–55 % e RAM +15–63 %. Il caso peggiore è EURUSD:
9,4 GB di picco con 4 worker. Sulle crypto questa volta il costo porta un guadagno
misurabile su DOGE (sopravvissuti +80 %, tasso di sopravvivenza 5,0 % → 8,3 %). Su ADA
cambia la composizione del pool ma non il risultato.

**Lettura.** La famiglia che conta davvero è il confronto tra medie mobili 1H e 4H/1D
(`ratio`). `spread`, `bb_pct_b` e `diffnorm` su rendimenti e RSI compaiono raramente tra i
sopravvissuti. Le regole xtf su DOGE sono molto ripetitive (26 feature per 80 regole), per
cui una parte dei nuovi sopravvissuti sono varianti della stessa idea. M4 o una
deduplicazione le ridurrebbero. Il WARN `kpi_width_high` ora usa la stima a 850
eventi per colonna riaggregata quando il pairing è attivo e suggerisce
`cross_timeframe_pairing=False` tra le opzioni.

### Confronto con main (senza multi-timeframe)

| Asset | main: tempo / RAM | branch: tempo / RAM | Verdetti, regole, eventi M1 |
|---|---|---|---|
| BTCEUR | 86,2 s / 2.533 MB | 88,9 s / 2.538 MB | identici |
| EURUSD | 234,8 s / 4.736 MB | 228,1 s / 4.203 MB | identici |
