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
