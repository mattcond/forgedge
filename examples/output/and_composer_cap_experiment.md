# Esperimento: tetto della composizione AND sugli strati A/B

**Data esecuzione:** 2026-12-03
**Domanda:** le regole migliori nascono dalla composizione di due eventi singoli.
Conviene ampliare la superficie di ricerca dell'AND composer, e a che costo?

## 1. Dove è vincolata la ricerca oggi

La composizione guidata dal grado (`grade_guided_compose`) esegue una chiamata
`ANDComposer.compose()` per ogni strato di grado. Gli strati fatti solo di gradi A/B
(`exhaustive_grades`) sono limitati da `exhaustive_safety_cap`, tutti gli altri da
`per_stratum_pair_cap=100`. Coppie che superano il Consistency Gate, conteggiate senza
alcun cap sugli input reali di M2 pass 1 (run ranged 4–10, training fino al 2025):

| Strato | DOGEUSDC: ammissibili / composte | ADAUSDC: ammissibili / composte |
|---|---:|---:|
| A×A | 787 / 787 | 146 / 146 |
| A×B | 6.499 / **5.000** | 1.858 / 1.858 |
| B×B | 241.040 / **5.000** | 12.769 / **5.000** |
| C×C | 155.036 / 100 | 77.538 / 100 |
| D×D | 941.003 / 100 | 1.583.240 / 100 |
| B×C | 358.058 / 100 | 50.764 / 100 |
| C×D | 471.742 / 100 | 556.484 / 100 |

Gradi del pool: DOGE A 55, B 1.257, C 1.165, D 3.668; ADA A 28, B 421, C 1.018, D 4.628.
Su crypto 1H il grado B non è raro (circa il 20 % del pool), quindi il tetto "di sicurezza"
è in realtà il vincolo che decide quanto di B×B viene esplorato. Enumerare tutte le
coppie ammissibili costa poco (circa 2 minuti); quello che costa è valutarle in M2, M3 e M4.

Le regole che sopravvivono al 2026 vengono quasi tutte da B×B: DOGE 75 su 80, ADA 75 su
111, più 31 da A×B. Gli strati con C e D producono 1–6 regole tradeable su 100 composte
e non hanno nessuna sopravvissuta su DOGE.

## 2. Modifica

`GradePairingConfig.exhaustive_safety_cap`: default **5.000 → 20.000**. Gli strati C/D
restano invariati (`per_stratum_pair_cap=100`).

## 3. Risultati (hold-out 2026, `n_jobs=4`, main e branch eseguiti in sequenza sulla stessa macchina)

| Asset | Versione | Composte | Promosse M2 | Tradeable | EDGE | Sopravvissute 2026 | Eccesso mediano | Tempo | RAM picco |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ADAUSDC | main (5.000) | 7.404 | 7.502 | 304 | 0 | 111 | 0,93 % | 596 s | 2.725 MB |
| ADAUSDC | branch (20.000) | 15.173 | 13.969 | 554 | **6** | **182** | 0,95 % | 612 s | 3.855 MB |
| DOGEUSDC | main (5.000) | 11.176 | 13.275 | 1.494 | 0 | 80 | 1,05 % | 702 s | 4.505 MB |
| DOGEUSDC | branch (20.000) | 27.675 | 29.338 | 5.002 | 0 | **252** | 1,15 % | 1.941 s | 8.942 MB |

- Tutte le sopravvissute hanno eccesso positivo sul baseline *always-on*. Le combinazioni
  di feature distinte sono praticamente pari al numero di regole (ADA 174/182, DOGE
  251/252): i nuovi sopravvissuti non sono solo varianti di soglia.
- **ADA:** B×B ora è composto per intero (12.769). Le sopravvissute da B×B passano da 75 a 146
  e compaiono 6 EDGE, **tutti sopravvissuti al 2026** (PF episodio 1,02–1,39 su 36–47
  episodi, eccesso +0,8–1,3 %). È la prima volta che un EDGE regge l'hold-out in questa
  serie. Sono però varianti della stessa idea: `delta_close_mdd_24_6 > 0.019` in AND con
  un calo del rapporto tra EMA veloce e lenta.
- **DOGE:** B×B passa dal 2 % all'8 % delle coppie ammissibili. Le sopravvissute crescono
  da 80 a 252 (B×B: 75 → 247), con un tasso di sopravvivenza stabile (5,4 % → 5,0 %).
- **Tempo per stadio, DOGE:** M2 pass 2 204 → 555 s, M3 225 → 610 s, M4 143 → 641 s.
  Il costo cresce con le regole tradeable (1.494 → 5.002), in particolare in M4.
- Su ADA il tempo totale resta quasi uguale perché M4 scende da 244 a 46 s: sopra 500
  regole il registry salta la matrice di correlazione (`max_correlation_pool=500`). Lo
  stesso salto riguarda DOGE, sia su main sia sul branch, quindi la deduplicazione in M4
  non avviene.

## 4. Lettura

Alzare il tetto degli strati A/B aumenta in modo netto le regole che reggono l'hold-out
(+64 % su ADA, +215 % su DOGE) senza peggiorarne la qualità media. Su ADA produce anche i
primi EDGE validati. Il costo dipende dall'asset: trascurabile su ADA, ×2,8 in tempo e ×2
in RAM su DOGE (8,9 GB di picco con 4 worker). Con molte regole tradeable il collo di
bottiglia passa a M3/M4. La deduplicazione in M4 sopra le 500 regole resta un limite
aperto.
